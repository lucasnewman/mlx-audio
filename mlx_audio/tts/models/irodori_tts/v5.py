"""Irodori-TTS v5: the diffusion Transformer and its five condition encoders.

MLX port of ``TextToLatentRFDiT`` (Irodori-TTS/irodori_tts/model.py, v5). The
conditions are the transcript (with tags), the speaker reference, the Voice and
Style captions and the audio a continuation follows (the *prefix*); every one of
them can be absent, and each has its own key/value projections in every
diffusion block, so one attention operation mixes self- and cross-attention.

Latents are (B, S, latent_dim) at 25 frames per second; flow time runs from 1
(noise) to 0 (audio).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .config import IrodoriV5DiTConfig
from .duration_units import build_duration_token_layout
from .model import (
    LowRankAdaLN,
    PretrainedConditionProjector,
    PretrainedTextBackbone,
    ReferenceLatentEncoder,
    RMSNorm,
    SwiGLU,
    get_timestep_embedding,
)

# Order of the condition keys/values in the joint attention.
CONTEXT_ORDER: Tuple[str, ...] = ("text", "speaker", "voice", "style", "prefix")
# Conditions classifier-free guidance can drop (the prefix is never dropped).
CONDITION_NAMES: Tuple[str, ...] = ("text", "speaker", "voice", "style")

# Largest |log| rate a duration scope tag may apply to the tokens it encloses.
DURATION_MAX_LOG_RATE = 3.0

KVPair = Tuple[mx.array, mx.array]
# Projected condition keys/values: condition name -> one (k, v) pair per block.
ContextKV = Dict[str, List[KVPair]]


# ---------------------------------------------------------------------------
# Tensor helpers
# ---------------------------------------------------------------------------


def patch_latents(
    seq: mx.array, mask: mx.array, patch_size: int
) -> Tuple[mx.array, mx.array]:
    """Patch a latent sequence along time, keeping an incomplete last patch.

      seq:  (B, S, D)   -> (B, ceil(S / patch), D * patch)
      mask: (B, S) bool -> (B, ceil(S / patch)) bool, any() over the window

    Invalid frames are zeroed before patching and the tail is zero-padded, so
    every real frame stays available, including a sequence shorter than one
    patch. Unlike the v1-v4 helper in model.py this never drops a partial
    patch: v5 feeds the prefix encoder sequences of arbitrary length.
    """
    if patch_size < 1:
        raise ValueError("patch_size must be positive")
    if seq.ndim != 3 or mask.ndim != 2:
        raise ValueError(
            f"Expected seq=(B,S,D), mask=(B,S), got seq={tuple(seq.shape)} "
            f"mask={tuple(mask.shape)}"
        )
    bsz, seq_len, dim = seq.shape
    seq = mx.where(mask[..., None], seq, mx.zeros_like(seq))
    padding = ((-seq_len) % patch_size) if seq_len else patch_size
    if padding:
        seq = mx.pad(seq, [(0, 0), (0, padding), (0, 0)])
        mask = mx.pad(mask.astype(mx.int8), [(0, 0), (0, padding)]) != 0
    patches = (seq_len + padding) // patch_size
    return (
        seq.reshape(bsz, patches, dim * patch_size),
        mx.any(mask.reshape(bsz, patches, patch_size), axis=-1),
    )


def rotary(x: mx.array, positions: mx.array) -> mx.array:
    """Rotate ``x`` (B, S, H, Dh) by per-row ``positions`` (B, S)."""
    dim = x.shape[-1]
    inv = 10000.0 ** (-mx.arange(0, dim, 2, dtype=mx.float32) / float(dim))
    angle = positions.astype(mx.float32)[:, :, None] * inv[None, None, :]
    cos = angle.cos()[:, :, None, :]
    sin = angle.sin()[:, :, None, :]
    even = x[..., 0::2].astype(mx.float32)
    odd = x[..., 1::2].astype(mx.float32)
    out = mx.stack([even * cos - odd * sin, even * sin + odd * cos], axis=-1)
    return out.reshape(x.shape).astype(x.dtype)


def half_rotary(x: mx.array, positions: mx.array) -> mx.array:
    """Rotate the first half of the heads; the other half carries no position."""
    # Upstream splits with torch.chunk(2), which rounds the first part up, so
    # an odd head count rotates the extra head rather than leaving it plain.
    half = (x.shape[-2] + 1) // 2
    return mx.concatenate(
        [rotary(x[..., :half, :], positions), x[..., half:, :]], axis=-2
    )


def masked_mean(state: mx.array, mask: mx.array) -> mx.array:
    """Mean of (B, S, D) over the valid positions of (B, S); zero without any."""
    mask_f = mask[..., None].astype(state.dtype)
    denom = mx.maximum(mx.sum(mask_f, axis=1), 1.0)
    return mx.sum(state * mask_f, axis=1) / denom


def prepend_masked_mean_token(
    state: mx.array, mask: mx.array
) -> Tuple[mx.array, mx.array]:
    """Prepend one summary token: the masked mean over time."""
    mask_f = mask[..., None].astype(state.dtype)
    denom = mx.maximum(mx.sum(mask_f, axis=1, keepdims=True), 1.0)
    mean_token = mx.sum(state * mask_f, axis=1, keepdims=True) / denom
    has_any = mx.any(mask, axis=1, keepdims=True)
    return (
        mx.concatenate([mean_token, state], axis=1),
        mx.concatenate([has_any, mask], axis=1),
    )


def _safe_token_mask(mask: mx.array) -> mx.array:
    """``mask`` with the first position forced valid in rows that have none.

    A fully masked input would make the pretrained backbone attend to nothing;
    upstream encodes with this mask and then zeroes the output with the real
    one, which also keeps the CFG caches reusable.
    """
    has_any = mx.any(mask, axis=1)
    first = mask[:, :1] | (~has_any)[:, None]
    if mask.shape[1] == 1:
        return first
    return mx.concatenate([first, mask[:, 1:]], axis=1)


# ---------------------------------------------------------------------------
# Encoded conditions
# ---------------------------------------------------------------------------


@dataclass
class V5Conditions:
    """The encoded conditions of a batch.

    States are (B, S, D) with their own S and D per condition, masks are (B, S)
    bool. A condition is absent for a row when its mask row is all False:
    dropping a condition only clears the mask and leaves the state in place, so
    the projected keys and values stay valid.

    ``prefix_positions`` (B, P) is the first frame of each prefix patch and
    ``target_start`` (B,) the frame the generated audio starts at, which is the
    length of the preceding audio.
    """

    text: mx.array
    text_mask: mx.array
    speaker: mx.array
    speaker_mask: mx.array
    voice: mx.array
    voice_mask: mx.array
    style: mx.array
    style_mask: mx.array
    prefix: mx.array
    prefix_mask: mx.array
    prefix_positions: mx.array
    target_start: mx.array

    def context_mask(self) -> mx.array:
        """The key mask of every condition, in :data:`CONTEXT_ORDER`."""
        return mx.concatenate(
            [getattr(self, name + "_mask") for name in CONTEXT_ORDER], axis=1
        )

    def drop(self, name: str) -> "V5Conditions":
        """These conditions with ``name`` removed from every row."""
        if name not in CONDITION_NAMES:
            raise ValueError(f"Unknown condition: {name}")
        key = name + "_mask"
        return replace(self, **{key: mx.zeros_like(getattr(self, key))})

    def with_text(self, text: mx.array, text_mask: mx.array) -> "V5Conditions":
        return replace(self, text=text, text_mask=text_mask)

    def with_speaker(self, speaker: mx.array, speaker_mask: mx.array) -> "V5Conditions":
        return replace(self, speaker=speaker, speaker_mask=speaker_mask)

    def with_prefix(
        self,
        prefix: mx.array,
        prefix_mask: mx.array,
        prefix_positions: mx.array,
        target_start: mx.array,
    ) -> "V5Conditions":
        """These conditions with the preceding audio of a continuation."""
        return replace(
            self,
            prefix=prefix,
            prefix_mask=prefix_mask,
            prefix_positions=prefix_positions,
            target_start=target_start,
        )


# ---------------------------------------------------------------------------
# Joint attention and diffusion block
# ---------------------------------------------------------------------------


class JointAttentionV5(nn.Module):
    """Attention from the target frames to themselves and to the five contexts.

    Target frames and prefix patches share one position axis in frames (rotary
    on half of the heads); the text, speaker, voice and style keys carry no
    position.
    """

    def __init__(self, cfg: IrodoriV5DiTConfig):
        super().__init__()
        dim, heads = int(cfg.model_dim), int(cfg.num_heads)
        if dim % heads != 0:
            raise ValueError(f"model_dim={dim} must be divisible by heads={heads}")
        if (dim // heads) % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wk_text = nn.Linear(cfg.text_dim, dim, bias=False)
        self.wv_text = nn.Linear(cfg.text_dim, dim, bias=False)
        self.wk_speaker = nn.Linear(cfg.speaker_dim, dim, bias=False)
        self.wv_speaker = nn.Linear(cfg.speaker_dim, dim, bias=False)
        self.wk_voice = nn.Linear(cfg.caption_dim, dim, bias=False)
        self.wv_voice = nn.Linear(cfg.caption_dim, dim, bias=False)
        self.wk_style = nn.Linear(cfg.caption_dim, dim, bias=False)
        self.wv_style = nn.Linear(cfg.caption_dim, dim, bias=False)
        # wk_latent / wv_latent project the preceding audio (the prefix).
        self.wk_latent = nn.Linear(cfg.prefix_dim, dim, bias=False)
        self.wv_latent = nn.Linear(cfg.prefix_dim, dim, bias=False)
        self.gate = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

        self.q_norm = RMSNorm((heads, self.head_dim), eps=cfg.norm_eps)
        self.k_norm = RMSNorm((heads, self.head_dim), eps=cfg.norm_eps)

    def project(self, name: str, state: mx.array) -> KVPair:
        """The projected keys and values of one condition's states."""
        suffix = "latent" if name == "prefix" else name
        wk, wv = getattr(self, "wk_" + suffix), getattr(self, "wv_" + suffix)
        bsz, seq_len = state.shape[:2]
        shape = (bsz, seq_len, self.heads, self.head_dim)
        return self.k_norm(wk(state).reshape(shape)), wv(state).reshape(shape)

    def project_context(self, cond: V5Conditions) -> Dict[str, KVPair]:
        """This block's projected condition keys and values.

        They depend on the condition states only -- not on the masks or on the
        noisy latents -- so a sampler computes them once and reuses them at
        every step, and a guidance branch that only drops a condition reuses
        them unchanged.
        """
        projected = {
            name: self.project(name, getattr(cond, name))
            for name in ("text", "speaker", "voice", "style")
        }
        k, v = self.project("prefix", cond.prefix)
        projected["prefix"] = (half_rotary(k, cond.prefix_positions), v)
        return projected

    def __call__(
        self,
        x: mx.array,
        context_kv: Dict[str, KVPair],
        latent_mask: mx.array,
        context_mask: mx.array,
        positions: mx.array,
    ) -> mx.array:
        bsz, seq_len, dim = x.shape
        shape = (bsz, seq_len, self.heads, self.head_dim)
        q = half_rotary(self.q_norm(self.wq(x).reshape(shape)), positions)
        k = half_rotary(self.k_norm(self.wk(x).reshape(shape)), positions)
        v = self.wv(x).reshape(shape)
        gate = self.gate(x)

        keys = [k] + [context_kv[name][0] for name in CONTEXT_ORDER]
        values = [v] + [context_kv[name][1] for name in CONTEXT_ORDER]
        # Condition dropout leaves arbitrary holes in the key mask, so this is
        # a key mask rather than a length. It stays boolean: an additive float
        # mask has to promote to the attention's own dtype, which would tie
        # this layer to whatever dtype the condition encoders happen to return.
        allowed = mx.concatenate([latent_mask, context_mask], axis=1)

        out = mx.fast.scaled_dot_product_attention(
            q=mx.transpose(q, (0, 2, 1, 3)),
            k=mx.transpose(mx.concatenate(keys, axis=1), (0, 2, 1, 3)),
            v=mx.transpose(mx.concatenate(values, axis=1), (0, 2, 1, 3)),
            scale=self.scale,
            mask=allowed[:, None, None, :],
        )
        out = mx.transpose(out, (0, 2, 1, 3)).reshape(bsz, seq_len, dim)
        return self.wo(out * mx.sigmoid(gate))


class DiffusionBlockV5(nn.Module):
    """Joint attention and a SwiGLU MLP, each normalized and gated by the
    timestep condition (see :class:`~.model.LowRankAdaLN`)."""

    def __init__(self, cfg: IrodoriV5DiTConfig):
        super().__init__()
        self.attention = JointAttentionV5(cfg)
        self.mlp = SwiGLU(cfg.model_dim, int(cfg.model_dim * cfg.mlp_ratio))
        self.attention_adaln = LowRankAdaLN(cfg.model_dim, cfg.adaln_rank, cfg.norm_eps)
        self.mlp_adaln = LowRankAdaLN(cfg.model_dim, cfg.adaln_rank, cfg.norm_eps)

    def __call__(
        self,
        x: mx.array,
        cond_embed: mx.array,
        context_kv: Dict[str, KVPair],
        latent_mask: mx.array,
        context_mask: mx.array,
        positions: mx.array,
    ) -> mx.array:
        h, gate = self.attention_adaln(x, cond_embed)
        x = x + gate * self.attention(
            h, context_kv, latent_mask, context_mask, positions
        )
        h, gate = self.mlp_adaln(x, cond_embed)
        return x + gate * self.mlp(h)


def _timestep_mlp(cfg: IrodoriV5DiTConfig) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(cfg.timestep_embed_dim, cfg.model_dim, bias=False),
        nn.SiLU(),
        nn.Linear(cfg.model_dim, cfg.model_dim, bias=False),
        nn.SiLU(),
        nn.Linear(cfg.model_dim, cfg.model_dim * 3, bias=False),
    )


# ---------------------------------------------------------------------------
# Duration predictor
# ---------------------------------------------------------------------------


class DurationSwiGLUBlockV5(nn.Module):
    """SwiGLU block modulated by the speaker, Voice and Style vectors.

    The Voice and Style projections have no bias, so a dropped caption (which
    pools to zero) contributes exactly nothing.
    """

    def __init__(
        self,
        *,
        dim: int,
        hidden_dim: int,
        norm_eps: float,
        speaker_dim: int,
        caption_dim: int,
    ):
        super().__init__()
        self.norm = RMSNorm(dim, eps=norm_eps)
        self.mlp = SwiGLU(dim, hidden_dim)
        # Zero-initialized (AdaRN-Zero): a fresh block ignores its conditions.
        self.modulation = nn.Linear(speaker_dim, dim * 3, bias=True)
        self.modulation.weight = self.modulation.weight * 0.0
        self.modulation.bias = self.modulation.bias * 0.0
        self.voice_modulation = nn.Linear(caption_dim, dim * 3, bias=False)
        self.voice_modulation.weight = self.voice_modulation.weight * 0.0
        self.style_modulation = nn.Linear(caption_dim, dim * 3, bias=False)
        self.style_modulation.weight = self.style_modulation.weight * 0.0

    def __call__(
        self,
        x: mx.array,
        speaker_vec: mx.array,
        voice_vec: mx.array,
        style_vec: mx.array,
    ) -> mx.array:
        h = self.norm(x)
        modulation = (
            self.modulation(nn.silu(speaker_vec))
            + self.voice_modulation(nn.silu(voice_vec))
            + self.style_modulation(nn.silu(style_vec))
        )
        shift, scale, gate = mx.split(modulation, 3, axis=-1)
        h = h * (1.0 + scale[:, None, :]) + shift[:, None, :]
        return x + mx.tanh(gate[:, None, :]) * self.mlp(h)


class DurationPredictorV5(nn.Module):
    """Tag-aware token-sum duration predictor.

    Every text token predicts its own frame count (a softplus) and the
    prediction is their sum. Scope tags add no frames and scale the tokens they
    enclose by a predicted rate, and the tokens of a closed ``[...]`` span are
    pooled into one unit that predicts one frame count (see
    :mod:`.duration_units`). The speaker, Voice and Style conditions enter as
    one vector each and modulate every block.
    """

    def __init__(
        self,
        *,
        text_dim: int,
        hidden_dim: int,
        layers: int,
        speaker_dim: int,
        caption_dim: int,
        norm_eps: float,
        token_init_frames: float,
        bracket_init_frames: float,
        scope_pairs: Sequence[Tuple[int, int]],
        bracket_vocab_size: int,
    ):
        super().__init__()
        self.text_dim = int(text_dim)
        self.speaker_dim = int(speaker_dim)
        # Plain Python, so it stays out of the module's parameters.
        self.scope_pairs = [(int(o), int(c)) for o, c in scope_pairs]

        self.null_speaker = mx.zeros((int(speaker_dim),))
        self.token_input_proj = nn.Linear(int(text_dim), int(hidden_dim))
        self.token_blocks = [
            DurationSwiGLUBlockV5(
                dim=int(hidden_dim),
                hidden_dim=int(hidden_dim),
                norm_eps=float(norm_eps),
                speaker_dim=int(speaker_dim),
                caption_dim=int(caption_dim),
            )
            for _ in range(int(layers))
        ]
        self.token_out_norm = RMSNorm(int(hidden_dim), eps=float(norm_eps))
        self.token_out_proj = nn.Linear(int(hidden_dim), 1)
        self.token_out_proj.weight = self.token_out_proj.weight * 0.0
        self.token_out_proj.bias = mx.full(
            self.token_out_proj.bias.shape,
            float(math.log(math.expm1(float(token_init_frames)))),
        )
        # Scope-tag rate: zero-initialized, so every scope starts at rate 1.
        self.scope_rate_norm = RMSNorm(int(hidden_dim), eps=float(norm_eps))
        self.scope_rate_out_proj = nn.Linear(int(hidden_dim), 1)
        self.scope_rate_out_proj.weight = self.scope_rate_out_proj.weight * 0.0
        self.scope_rate_out_proj.bias = self.scope_rate_out_proj.bias * 0.0
        # Frame count of one [...] unit.
        self.unit_out_norm = RMSNorm(int(hidden_dim), eps=float(norm_eps))
        self.unit_out_proj = nn.Linear(int(hidden_dim), 1)
        self.unit_out_proj.weight = self.unit_out_proj.weight * 0.0
        self.unit_out_proj.bias = mx.full(
            self.unit_out_proj.bias.shape,
            float(math.log(math.expm1(float(bracket_init_frames)))),
        )
        # Per-vocabulary bracket flags, stored with the weights so inference
        # needs no tokenizer-side bracket handling (duration_units.py).
        self.bracket_codes = mx.zeros((int(bracket_vocab_size),), dtype=mx.int8)

    def _speaker_vec(self, speaker_state: mx.array, has_speaker: mx.array) -> mx.array:
        batch = speaker_state.shape[0]
        null_vec = mx.broadcast_to(
            self.null_speaker.astype(speaker_state.dtype)[None, :],
            (batch, self.speaker_dim),
        )
        return mx.where(has_speaker[:, None], speaker_state[:, 0], null_vec)

    def __call__(
        self,
        text_state: mx.array,
        *,
        text_mask: mx.array,
        text_ids: mx.array,
        speaker_state: mx.array,
        has_speaker: mx.array,
        voice_vec: mx.array,
        style_vec: mx.array,
    ) -> mx.array:
        """``log1p(frames)`` per row, shape (B,) float32."""
        if text_state.ndim != 3 or text_state.shape[-1] != self.text_dim:
            raise ValueError(
                f"text_state must have shape (B, S, {self.text_dim}), "
                f"got {tuple(text_state.shape)}"
            )
        speaker_vec = self._speaker_vec(
            speaker_state.astype(text_state.dtype), has_speaker.astype(mx.bool_)
        )
        voice_vec = voice_vec.astype(text_state.dtype)
        style_vec = style_vec.astype(text_state.dtype)

        h = self.token_input_proj(text_state)
        for block in self.token_blocks:
            h = block(h, speaker_vec, voice_vec, style_vec)

        token_frames = nn.softplus(
            self.token_out_proj(self.token_out_norm(h))[..., 0].astype(mx.float32)
        )
        alpha = self.scope_rate_out_proj(self.scope_rate_norm(h))[..., 0].astype(
            mx.float32
        )
        mx.eval(h, token_frames, alpha)

        codes = np.array(self.bracket_codes)
        if not codes.any():
            # Without the table a [...] span would be summed token by token
            # instead of counting as one event.
            raise RuntimeError(
                "Duration bracket code table is empty; this checkpoint's "
                "duration_predictor.bracket_codes did not load."
            )
        ids_np = np.array(text_ids)
        mask_np = np.array(text_mask)
        totals = []
        for row in range(text_state.shape[0]):
            length = int(mask_np[row].sum())
            if length <= 0:
                totals.append(mx.array(0.0, dtype=mx.float32))
                continue
            layout = build_duration_token_layout(
                ids_np[row, :length],
                bracket_codes=codes,
                scope_pairs=self.scope_pairs,
            )
            frames = token_frames[row, :length]
            if layout.scope_source.shape[1]:
                source = layout.scope_source
                present = source >= 0
                gathered = alpha[row, :length][
                    mx.array(np.maximum(source, 0).reshape(-1))
                ].reshape(source.shape)
                log_rate = mx.sum(
                    mx.where(mx.array(present), gathered, mx.zeros_like(gathered)),
                    axis=-1,
                )
                frames = frames * mx.exp(
                    mx.clip(log_rate, -DURATION_MAX_LOG_RATE, DURATION_MAX_LOG_RATE)
                )
            frames = mx.where(mx.array(layout.silent), mx.zeros_like(frames), frames)
            frames = frames + self._unit_frames(h[row, :length], layout, length)
            totals.append(mx.sum(frames))

        total = mx.stack(totals)
        return mx.log1p(mx.maximum(total, 0.0)).astype(mx.float32)

    def _unit_frames(self, h_row: mx.array, layout, length: int) -> mx.array:
        """Per-token share of the frame counts of the row's ``[...]`` units.

        Each unit's tokens are mean-pooled into one state that predicts one
        frame count; that count is split evenly over its tokens so the token
        sum still adds up to the row's total.
        """
        num_units = layout.num_units
        if num_units <= 0:
            return mx.zeros((length,), dtype=mx.float32)
        members = [np.nonzero(layout.unit == unit)[0] for unit in range(num_units)]
        pooled = mx.stack(
            [mx.mean(h_row[mx.array(index)], axis=0) for index in members]
        )
        unit_frames = nn.softplus(
            self.unit_out_proj(self.unit_out_norm(pooled))[..., 0].astype(mx.float32)
        )
        counts = mx.array([float(len(index)) for index in members], dtype=mx.float32)
        share = unit_frames / mx.maximum(counts, 1.0)
        is_member = layout.unit >= 0
        per_token = share[mx.array(np.where(is_member, layout.unit, 0))]
        return mx.where(
            mx.array(is_member), per_token, mx.zeros_like(per_token)
        ).astype(mx.float32)


# ---------------------------------------------------------------------------
# The model
# ---------------------------------------------------------------------------


class IrodoriDiTV5(nn.Module):
    """Text, reference, Voice/Style caption and preceding-audio conditioned flow
    model over DACVAE latents, with a tag-aware duration predictor."""

    def __init__(self, cfg: IrodoriV5DiTConfig):
        super().__init__()
        self.cfg = cfg
        flow = str(cfg.flow_parameterization).strip().lower()
        if flow not in {"rf_velocity", "meanflow"}:
            raise ValueError(
                "flow_parameterization must be 'rf_velocity' or 'meanflow', "
                f"got {cfg.flow_parameterization!r}."
            )
        self.cfg.flow_parameterization = flow
        if not cfg.text_encoder_config:
            raise ValueError("A v5 config requires dit.text_encoder_config.")

        # The captions have their own backbone with independent weights; both
        # are built from the one stored backbone config.
        self.pretrained_text_backbone = PretrainedTextBackbone(cfg.text_encoder_config)
        self.pretrained_caption_backbone = PretrainedTextBackbone(
            cfg.text_encoder_config
        )
        hidden = self.pretrained_text_backbone.hidden_size
        self.text_encoder = self._projector(hidden, cfg.text_dim)
        # caption_encoder/caption_norm belong to the Voice caption, and
        # style_encoder/style_norm to the Style caption; the names are
        # upstream's, which kept them for checkpoint compatibility with v4.1.
        self.caption_encoder = self._projector(hidden, cfg.caption_dim)
        self.style_encoder = self._projector(hidden, cfg.caption_dim)
        self.text_norm = RMSNorm(cfg.text_dim, eps=cfg.norm_eps)
        self.caption_norm = RMSNorm(cfg.caption_dim, eps=cfg.norm_eps)
        self.style_norm = RMSNorm(cfg.caption_dim, eps=cfg.norm_eps)

        self.speaker_encoder = ReferenceLatentEncoder(
            in_dim=cfg.speaker_patched_latent_dim,
            dim=cfg.speaker_dim,
            heads=cfg.speaker_heads,
            num_layers=cfg.speaker_layers,
            mlp_ratio=cfg.speaker_mlp_ratio,
            norm_eps=cfg.norm_eps,
        )
        self.speaker_norm = RMSNorm(cfg.speaker_dim, eps=cfg.norm_eps)
        self.prefix_encoder = ReferenceLatentEncoder(
            in_dim=cfg.prefix_patched_latent_dim,
            dim=cfg.prefix_dim,
            heads=cfg.prefix_heads,
            num_layers=cfg.prefix_layers,
            mlp_ratio=cfg.prefix_mlp_ratio,
            norm_eps=cfg.norm_eps,
        )
        self.prefix_norm = RMSNorm(cfg.prefix_dim, eps=cfg.norm_eps)

        self.duration_predictor = None
        if cfg.use_duration_predictor:
            self.duration_predictor = DurationPredictorV5(
                text_dim=cfg.text_dim,
                hidden_dim=cfg.duration_hidden_dim,
                layers=cfg.duration_layers,
                speaker_dim=cfg.speaker_dim,
                caption_dim=cfg.caption_dim,
                norm_eps=cfg.norm_eps,
                token_init_frames=cfg.duration_token_init_frames,
                bracket_init_frames=cfg.duration_bracket_init_frames,
                scope_pairs=cfg.scope_token_pairs,
                bracket_vocab_size=cfg.text_vocab_size_resolved,
            )

        self.cond_module = _timestep_mlp(cfg)
        self.delta_cond_module = _timestep_mlp(cfg) if cfg.use_meanflow else None
        self.in_proj = nn.Linear(cfg.latent_dim, cfg.model_dim, bias=True)
        self.blocks = [DiffusionBlockV5(cfg) for _ in range(cfg.num_layers)]
        self.out_norm = RMSNorm(cfg.model_dim, eps=cfg.norm_eps)
        self.out_proj = nn.Linear(cfg.model_dim, cfg.latent_dim, bias=True)

    @property
    def dtype(self):
        """The dtype the diffusion blocks run in.

        Read from a norm weight, never from a Linear: a quantized Linear keeps
        its weight packed as uint32, and casting activations to that would
        truncate them to integers.
        """
        return self.out_norm.weight.dtype

    def _projector(self, backbone_dim: int, output_dim: int):
        return PretrainedConditionProjector(
            backbone_dim,
            output_dim,
            projector_type="residual_mlp",
            hidden_ratio=self.cfg.pretrained_projector_hidden_ratio,
            norm_eps=self.cfg.norm_eps,
        )

    # ------------------------------------------------------------------ conditions

    @staticmethod
    def _encode_tokens(projector, backbone, ids: mx.array, mask: mx.array) -> mx.array:
        state = projector(backbone, ids, _safe_token_mask(mask))
        return state * mask[..., None].astype(state.dtype)

    def encode_text(self, ids: mx.array, mask: mx.array) -> mx.array:
        """Transcript states (B, S, text_dim) for token ids and their mask."""
        return self.text_norm(
            self._encode_tokens(
                self.text_encoder, self.pretrained_text_backbone, ids, mask
            )
        )

    def encode_speaker(
        self, ref_latent: mx.array, ref_mask: mx.array
    ) -> Tuple[mx.array, mx.array]:
        """The speaker condition: a summary token followed by the reference's
        latent patches."""
        patched, patch_mask = patch_latents(
            ref_latent, ref_mask, self.cfg.speaker_patch_size
        )
        # The shared latent encoder's rotary helper returns float32; keep every
        # condition in the checkpoint's dtype so the blocks run in one dtype.
        state = self.speaker_norm(
            self.speaker_encoder(patched, patch_mask).astype(self.dtype)
        )
        return prepend_masked_mean_token(state, patch_mask)

    def encode_prefix(
        self, latent: mx.array, mask: mx.array
    ) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
        """Encode the audio preceding the target.

        Returns the patch states, their mask, their positions and the frame the
        target starts at. Positions stay in frames: the encoder's own RoPE runs
        over patch indices, but the keys the DiT attends to carry the first
        frame of each patch, counted from the start of the given audio.
        """
        target_start = mx.sum(mask.astype(mx.int32), axis=1)
        patched, patch_mask = patch_latents(latent, mask, self.cfg.prefix_patch_size)
        positions = mx.broadcast_to(
            mx.arange(patched.shape[1], dtype=mx.int32)[None]
            * int(self.cfg.prefix_patch_size),
            (latent.shape[0], patched.shape[1]),
        )
        state = self.prefix_norm(
            self.prefix_encoder(patched, patch_mask).astype(self.dtype)
        )
        return state, patch_mask, positions, target_start

    def encode_conditions(
        self,
        *,
        text_ids: mx.array,
        text_mask: mx.array,
        voice_ids: mx.array,
        voice_mask: mx.array,
        style_ids: mx.array,
        style_mask: mx.array,
        ref_latent: mx.array,
        ref_mask: mx.array,
        prefix_latent: Optional[mx.array] = None,
        prefix_mask: Optional[mx.array] = None,
    ) -> V5Conditions:
        """Encode every condition of a batch.

        Without ``prefix_latent`` the preceding audio is one masked placeholder
        patch and the target starts at frame 0.
        """
        text = self.encode_text(text_ids, text_mask)
        voice = self.caption_norm(
            self._encode_tokens(
                self.caption_encoder,
                self.pretrained_caption_backbone,
                voice_ids,
                voice_mask,
            )
        )
        style = self.style_norm(
            self._encode_tokens(
                self.style_encoder,
                self.pretrained_caption_backbone,
                style_ids,
                style_mask,
            )
        )
        speaker, speaker_mask = self.encode_speaker(ref_latent, ref_mask)

        batch = text.shape[0]
        if prefix_latent is not None and prefix_latent.shape[1] > 0:
            prefix, prefix_patch_mask, prefix_positions, target_start = (
                self.encode_prefix(prefix_latent, prefix_mask)
            )
        else:
            prefix = mx.zeros((batch, 1, self.cfg.prefix_dim), dtype=text.dtype)
            prefix_patch_mask = mx.zeros((batch, 1), dtype=mx.bool_)
            prefix_positions = mx.zeros((batch, 1), dtype=mx.int32)
            target_start = mx.zeros((batch,), dtype=mx.int32)

        return V5Conditions(
            text=text,
            text_mask=text_mask,
            speaker=speaker,
            speaker_mask=speaker_mask,
            voice=voice,
            voice_mask=voice_mask,
            style=style,
            style_mask=style_mask,
            prefix=prefix,
            prefix_mask=prefix_patch_mask,
            prefix_positions=prefix_positions,
            target_start=target_start,
        )

    def project_context(self, cond: V5Conditions) -> ContextKV:
        """Every block's projected condition keys and values, by condition."""
        per_block = [block.attention.project_context(cond) for block in self.blocks]
        return {
            name: [block_kv[name] for block_kv in per_block] for name in CONTEXT_ORDER
        }

    def project_condition(self, name: str, state: mx.array) -> List[KVPair]:
        """Every block's projected keys and values of one condition's states.

        A guidance branch that replaces a condition's states (the tag branch,
        or a noise speaker) reprojects only that condition and reuses the rest.
        """
        return [block.attention.project(name, state) for block in self.blocks]

    # ------------------------------------------------------------------ prediction

    def _timestep_condition(
        self, t: mx.array, delta_t: Optional[mx.array], dtype
    ) -> mx.array:
        t_embed = get_timestep_embedding(t, self.cfg.timestep_embed_dim).astype(dtype)
        cond_embed = self.cond_module(t_embed)
        if self.delta_cond_module is not None:
            if delta_t is None:
                raise ValueError("delta_t is required for a MeanFlow forward pass.")
            delta_embed = get_timestep_embedding(
                delta_t, self.cfg.timestep_embed_dim
            ).astype(dtype)
            cond_embed = cond_embed + self.delta_cond_module(delta_embed)
        elif delta_t is not None:
            raise ValueError("delta_t was provided to an RF velocity model.")
        return cond_embed[:, None, :]

    def velocity(
        self,
        x_t: mx.array,
        t: mx.array,
        context_kv: ContextKV,
        context_mask: mx.array,
        target_start: mx.array,
        latent_mask: mx.array,
        delta_t: Optional[mx.array] = None,
    ) -> mx.array:
        """Velocity for noisy latents under projected conditions.

        ``x_t`` is (B, S, latent_dim) at flow times ``t`` (B,), ``context_mask``
        the key mask of the conditions in :data:`CONTEXT_ORDER`, and
        ``target_start`` (B,) the first target frame's position. A MeanFlow
        model takes the interval length ``delta_t`` and returns the average
        velocity over it. Returns (B, S, latent_dim) float32, zero outside the
        latent mask.
        """
        # The blocks run in the checkpoint's dtype, as upstream's sampler does;
        # the velocity comes back as float32 for the sampler to integrate.
        cond_embed = self._timestep_condition(t, delta_t, self.dtype)
        positions = (
            target_start.astype(mx.int32)[:, None]
            + mx.arange(x_t.shape[1], dtype=mx.int32)[None]
        )
        x = self.in_proj(x_t.astype(self.dtype))
        for index, block in enumerate(self.blocks):
            block_kv = {name: context_kv[name][index] for name in CONTEXT_ORDER}
            x = block(x, cond_embed, block_kv, latent_mask, context_mask, positions)
        x = self.out_proj(self.out_norm(x)).astype(mx.float32)
        return x * latent_mask[..., None].astype(mx.float32)

    def duration_log_frames(self, cond: V5Conditions, text_ids: mx.array) -> mx.array:
        """The duration predictor's ``log1p(frames)`` per row, (B,) float32.

        ``text_ids`` are the ids behind ``cond.text``; the preceding audio is
        not used, and for a continuation the predictor reads only the new text.
        """
        if self.duration_predictor is None:
            raise RuntimeError("Duration predictor is disabled for this model.")
        return self.duration_predictor(
            cond.text,
            text_mask=cond.text_mask,
            text_ids=text_ids,
            speaker_state=cond.speaker,
            has_speaker=mx.any(cond.speaker_mask, axis=1),
            voice_vec=masked_mean(cond.voice, cond.voice_mask),
            style_vec=masked_mean(cond.style, cond.style_mask),
        )
