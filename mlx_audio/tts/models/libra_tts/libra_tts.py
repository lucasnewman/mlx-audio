"""Libra-TTS model implementation for MLX-Audio."""

from __future__ import annotations

import math
import os
import shutil
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio.tts.models.base import GenerationResult

from .codec import CodecDecoder
from .config import ModelConfig, SamplingConfig, StackConfig
from .frontend import ChineseSplit, EnglishLexicon, FrontEnd, language_runs
from .prompt import Prompt, Tokenizer, build_prompt

_PROJ_NAMES = ("q", "k", "v", "o", "gate", "up", "down")
_NORM_NAMES = ("ln1", "ln2", "qn", "kn")

# Counter-based hash constants for deterministic Gumbel-max sampling (matches libra_tts.sampling)
_K_SEED = 0x9E3779B1
_K_STEP = 0x85EBCA77
_K_GROUP = 0xC2B2AE3D
_K_TOK = 0x27D4EB2F


def _u32(val: int) -> mx.array:
    return mx.array(val & 0xFFFFFFFF, dtype=mx.uint32)


def _fmix32(h: mx.array) -> mx.array:
    h = h ^ (h >> 16)
    h = h * _u32(0x85EBCA6B)
    h = h ^ (h >> 13)
    h = h * _u32(0xC2B2AE35)
    return h ^ (h >> 16)


def _gumbel_argmax(
    x: mx.array, seed: mx.array, frame: mx.array, group: int
) -> mx.array:
    """argmax(x + Gumbel noise) with deterministic hash of (seed, frame, group, token)."""
    tok = mx.arange(x.shape[-1], dtype=mx.uint32) * _u32(_K_TOK)
    h = _fmix32(
        seed.astype(mx.uint32) * _u32(_K_SEED)
        + frame.astype(mx.uint32) * _u32(_K_STEP)
        + _u32(group * _K_GROUP)
    )
    h = _fmix32(_fmix32(h[:, None] ^ tok[None, :]) + _u32(0x6A09E667))
    u = ((h >> 8).astype(mx.float32) + 0.5) / float(1 << 24)
    return mx.argmax(x - mx.log(-mx.log(u)), axis=-1)


def _top_k(x: mx.array, k: int) -> mx.array:
    if k <= 0 or k >= x.shape[-1]:
        return x
    kth = mx.min(mx.topk(x, k, axis=-1), axis=-1, keepdims=True)
    return mx.where(x < kth, -mx.inf, x)


def _sample_code(
    logits: mx.array,
    temperature: float,
    top_k: int,
    seeds: mx.array,
    frame: mx.array,
    group: int,
) -> mx.array:
    if temperature <= 0:
        return mx.argmax(logits, axis=-1)
    return _gumbel_argmax(_top_k(logits / temperature, top_k), seeds, frame, group)


def _format_duration(seconds: float) -> str:
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"


# ---------------------------------------------------------------- Audio post-processing (0.1.3)
def end_run_on(
    audio: np.ndarray,
    estimated_frames: float,
    sample_rate: int = 24000,
    frame_rate: float = 12.5,
    silence_db: float = -50.0,
    silent_s: float = 3.5,
    min_fraction: float = 0.3,
    tail_s: float = 0.35,
) -> np.ndarray:
    """Trim run-on near-silence after speech has been heard."""
    n = int(round(sample_rate / frame_rate))
    k = len(audio) // n
    if k == 0:
        return audio
    loud = np.square(audio[: k * n].reshape(k, n).astype(np.float64)).mean(1) > 10 ** (
        silence_db / 10
    )
    need = max(1, int(round(silent_s * frame_rate)))
    voiced, run, last = False, 0, 0
    for i, v in enumerate(loud):
        if v:
            voiced, run, last = True, 0, i + 1
        elif voiced:
            run += 1
            if run >= need and i + 1 >= min_fraction * estimated_frames:
                return audio[: last * n + int(round(tail_s * sample_rate))]
    return audio


def _moving_rms(x: np.ndarray, win: int) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    n = len(x64)
    if win <= 1 or n == 0:
        return np.abs(x64)
    left = (win - 1) // 2
    right = win - 1 - left
    cs = np.zeros(n + win, dtype=np.float64)
    np.cumsum(x64 * x64, out=cs[left + 1 : left + 1 + n])
    if right > 0:
        cs[left + 1 + n :] = cs[left + n]
    return np.sqrt(np.maximum((cs[win:] - cs[:-win]) / float(win), 0.0))


def _cosine_fade(n: int) -> np.ndarray:
    if n <= 1:
        return np.zeros(n, dtype=np.float64)
    return 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n, dtype=np.float64)))


_BLIP_WINDOW_S = 0.010
_BLIP_RMS = 0.01
_BLIP_MAX_S = 0.12
_BLIP_GAP_S = 0.15
_BLIP_MARGIN_S = 0.020


def trim_end_blip(
    audio: np.ndarray,
    sr: int = 24000,
    win_s: float = _BLIP_WINDOW_S,
    rms_thr: float = _BLIP_RMS,
    max_blip_s: float = _BLIP_MAX_S,
    min_silence_s: float = _BLIP_GAP_S,
    end_margin_s: float = _BLIP_MARGIN_S,
    fade_s: float = 0.015,
    *,
    prior_speech: bool = False,
) -> np.ndarray:
    """Remove a stray end-of-clip blip following silence using a short raised-cosine fade."""
    arr = np.asarray(audio)
    if arr.size == 0:
        return arr
    mono = arr if arr.ndim == 1 else arr.mean(axis=1)
    n = len(mono)
    win = max(1, int(round(win_s * sr)))
    if n < win:
        return arr
    e = _moving_rms(mono, win)
    on = e > rms_thr
    z = np.flatnonzero(on)
    if len(z) == 0 or (n - int(z[-1])) > int(round(end_margin_s * sr)):
        return arr
    last_on = int(z[-1])
    off = np.flatnonzero(~on[:last_on])
    if len(off) == 0:
        return arr
    st = int(off[-1]) + 1
    if (last_on - st) / float(sr) > max_blip_s:
        return arr
    prev = np.flatnonzero(on[:st])
    if len(prev) == 0 and not prior_speech:
        return arr
    prev_end = int(prev[-1]) if len(prev) else -1
    if (st - prev_end) / float(sr) < min_silence_s:
        return arr
    fade_n = max(1, int(round(fade_s * sr)))
    cut_end = max(prev_end + 1, st - win)
    fade_start = max(prev_end + 1, cut_end - fade_n)
    out = arr[:cut_end].copy()
    n_fade = cut_end - fade_start
    if n_fade > 0:
        ramp = _cosine_fade(n_fade)
        if out.ndim == 1:
            out[fade_start:] = (out[fade_start:].astype(np.float64) * ramp).astype(
                arr.dtype
            )
        else:
            out[fade_start:] = (
                out[fade_start:].astype(np.float64) * ramp[:, None]
            ).astype(arr.dtype)
    return out


# ---------------------------------------------------------------- Graceful front-end loader
class _PartialEnglishLexicon(EnglishLexicon):
    """EnglishLexicon that degrades gracefully if en_lexicon.tsv or en_acronyms.txt is missing."""

    def __init__(self, lexicon: str, acronyms: str):
        self.acronyms: Dict[str, bool] = {}
        if os.path.isfile(acronyms):
            with open(acronyms, encoding="utf-8") as f:
                for line in f:
                    if line.strip() and not line.startswith("#"):
                        name, *form = line.split()
                        self.acronyms[name] = form == ["joined"]
        else:
            warnings.warn(
                f"Libra-TTS front-end file missing ({acronyms}); English abbreviation "
                "hints disabled.",
                stacklevel=3,
            )

        self.entries: Dict[tuple, List[List[str]]] = {}
        if os.path.isfile(lexicon):
            from .frontend import LEX_WORD, fold

            with open(lexicon, encoding="utf-8") as f:
                for line in f:
                    if not line.strip() or line.startswith("#"):
                        continue
                    name, arpa, case = line.rstrip("\n").split("\t")[:3]
                    words = LEX_WORD.findall(name)
                    key = (
                        ("exact",) + tuple(words)
                        if case == "exact"
                        else tuple(fold(w) for w in words)
                    )
                    self.entries[key] = [p.split() for p in arpa.split("|")]
        else:
            warnings.warn(
                f"Libra-TTS front-end file missing ({lexicon}); English lexicon "
                "pronunciation hints disabled.",
                stacklevel=3,
            )
        self.longest = max((len(k) for k in self.entries), default=1)


class _SafeFrontEnd(FrontEnd):
    """FrontEnd wrapper that falls back cleanly when optional front-end files are absent."""

    def __init__(self, cfg: ModelConfig, tok: Tokenizer):
        self.cfg = cfg
        self.tok = tok
        lexicon = cfg.file("frontend", "en_lexicon.tsv")
        acronyms = cfg.file("frontend", "en_acronyms.txt")
        zh_path = cfg.file("frontend", "zh_rare_tokens.json")
        if os.path.isfile(lexicon) and os.path.isfile(acronyms):
            self.en = EnglishLexicon(lexicon, acronyms)
        else:
            self.en = _PartialEnglishLexicon(lexicon, acronyms)
        if os.path.isfile(zh_path):
            self.zh = ChineseSplit(zh_path, tok)
        else:
            warnings.warn(
                f"Libra-TTS front-end file missing ({zh_path}); Chinese rare-token "
                "splitting disabled.",
                stacklevel=3,
            )
            self.zh = lambda ids: list(ids)
        self._kana: Optional[Callable[[str], str]] = None


# ---------------------------------------------------------------- Neural modules
class LowRankLinear(nn.Module):
    """Factored linear layer `y = (x @ V^T) @ U^T (+ b)` stored as two `nn.Linear`s."""

    def __init__(
        self, in_features: int, out_features: int, rank: int, bias: bool = False
    ):
        super().__init__()
        self.v = nn.Linear(in_features, rank, bias=False)
        self.u = nn.Linear(rank, out_features, bias=bias)

    def __call__(self, x: mx.array) -> mx.array:
        return self.u(self.v(x))


class LowRankEmbedding(nn.Module):
    """Factored embedding `A[ids] @ B` stored as `nn.Embedding` + `nn.Linear`."""

    def __init__(self, num_embeddings: int, out_dim: int, rank: int):
        super().__init__()
        self.embed = nn.Embedding(num_embeddings, rank)
        self.proj = nn.Linear(rank, out_dim, bias=False)

    def __call__(self, ids: mx.array) -> mx.array:
        return self.proj(self.embed(ids))


def _make_linear(
    in_features: int, out_features: int, rank: Optional[int], bias: bool = False
) -> nn.Module:
    if rank is None:
        return nn.Linear(in_features, out_features, bias=bias)
    return LowRankLinear(in_features, out_features, rank, bias=bias)


def _make_embedding(
    num_embeddings: int, out_dim: int, rank: Optional[int]
) -> nn.Module:
    if rank is None:
        return nn.Embedding(num_embeddings, out_dim)
    return LowRankEmbedding(num_embeddings, out_dim, rank)


def _linear_add_bias(layer: nn.Module, x: mx.array) -> mx.array:
    """Compute `(x @ W^T) + b` on unquantized biased nn.Linear to match libra_tts Op bit-for-bit."""
    if type(layer) is nn.Linear and "bias" in layer:
        return (x @ layer.weight.T) + layer.bias
    return layer(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: StackConfig):
        super().__init__()
        self.n_heads = cfg.heads
        self.n_kv = cfg.kv_heads
        self.head_dim = cfg.head_dim
        self.eps = cfg.eps
        self.rope_theta = cfg.rope_theta
        self.scale = cfg.head_dim**-0.5

        q_dim = cfg.heads * cfg.head_dim
        kv_dim = cfg.kv_heads * cfg.head_dim

        self.ln1 = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.ln2 = nn.RMSNorm(cfg.hidden, eps=cfg.eps)
        self.qn = nn.RMSNorm(cfg.head_dim, eps=cfg.eps)
        self.kn = nn.RMSNorm(cfg.head_dim, eps=cfg.eps)

        self.q = _make_linear(cfg.hidden, q_dim, cfg.rank)
        self.k = _make_linear(cfg.hidden, kv_dim, cfg.rank)
        self.v = _make_linear(cfg.hidden, kv_dim, cfg.rank)
        self.o = _make_linear(q_dim, cfg.hidden, cfg.rank)
        self.gate = _make_linear(cfg.hidden, cfg.intermediate, cfg.rank)
        self.up = _make_linear(cfg.hidden, cfg.intermediate, cfg.rank)
        self.down = _make_linear(cfg.intermediate, cfg.hidden, cfg.rank)

    def call_with_cache(
        self,
        x: mx.array,
        offset: int | mx.array,
        kv_write: Callable[[mx.array, mx.array], Tuple[mx.array, mx.array]],
        mask: Any,
    ) -> mx.array:
        batch, seq_len, _ = x.shape
        h = self.ln1(x)
        q = self.qn(
            self.q(h).reshape(batch, seq_len, self.n_heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        kk = self.kn(
            self.k(h).reshape(batch, seq_len, self.n_kv, self.head_dim)
        ).transpose(0, 2, 1, 3)
        v = (
            self.v(h)
            .reshape(batch, seq_len, self.n_kv, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        q = mx.fast.rope(
            q,
            self.head_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=offset,
        )
        kk = mx.fast.rope(
            kk,
            self.head_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=offset,
        )
        k_all, v_all = kv_write(kk, v)
        attn = mx.fast.scaled_dot_product_attention(
            q, k_all, v_all, scale=self.scale, mask=mask
        )
        x = x + self.o(
            attn.transpose(0, 2, 1, 3).reshape(
                batch, seq_len, self.n_heads * self.head_dim
            )
        )
        h = self.ln2(x)
        g = self.gate(h)
        return x + self.down((g * mx.sigmoid(g)) * self.up(h))

    def __call__(self, x: mx.array, mask: Any = "causal") -> mx.array:
        return self.call_with_cache(x, 0, lambda k, v: (k, v), mask)


class TransformerStack(nn.Module):
    def __init__(self, cfg: StackConfig):
        super().__init__()
        self.n_heads = cfg.heads
        self.n_kv = cfg.kv_heads
        self.head_dim = cfg.head_dim
        self.eps = cfg.eps
        self.layers = [TransformerBlock(cfg) for _ in range(cfg.layers)]
        self.norm = nn.RMSNorm(cfg.hidden, eps=cfg.eps)

    def __call__(self, x: mx.array, mask: Any = "causal") -> mx.array:
        for layer in self.layers:
            x = layer(x, mask=mask)
        return self.norm(x)


def copy_supporting_files(source: Path, destination: Path) -> None:
    """Copy the tokenizer and front-end files; `convert` merges both weight files."""
    for name in ("tokenizer.json", "LICENSE", "README.md"):
        if (source / name).is_file():
            shutil.copy(source / name, destination)
    if (source / "frontend").is_dir():
        shutil.copytree(
            source / "frontend", destination / "frontend", dirs_exist_ok=True
        )


class Model(nn.Module):
    """Libra-TTS 0.3B multilingual TTS model with bundled causal 12 Hz codec decoder."""

    # Converted checkpoints hold the codec in model.safetensors.
    merged_weight_files = ("codec.safetensors",)

    def __init__(self, config: ModelConfig | Dict[str, Any]):
        super().__init__()
        if isinstance(config, dict):
            config = ModelConfig.from_dict(config)
        self.config = config

        self.talker = TransformerStack(config.talker)
        self.predictor = TransformerStack(config.predictor)
        self.text_emb = _make_embedding(
            config.text_vocab_size, config.talker.hidden, config.text_emb_rank
        )
        self.codec_emb = _make_embedding(
            config.talker.vocab, config.talker.hidden, config.codec_emb_rank
        )
        self.fc1 = nn.Linear(config.talker.hidden, config.talker.hidden, bias=True)
        self.fc2 = nn.Linear(config.talker.hidden, config.talker.hidden, bias=True)
        self.codec_head = nn.Linear(
            config.talker.hidden, config.talker.vocab, bias=False
        )
        n_res = config.num_code_groups - 1
        self.pred_emb = [
            _make_embedding(
                config.codebook_size, config.talker.hidden, config.pred_emb_rank
            )
            for _ in range(n_res)
        ]
        self.pred_head = [
            _make_linear(
                config.predictor.hidden, config.predictor.vocab, config.pred_head_rank
            )
            for _ in range(n_res)
        ]
        self.pred_proj = (
            nn.Linear(config.talker.hidden, config.predictor.hidden, bias=True)
            if config.use_pred_proj
            else None
        )
        self.decoder = CodecDecoder(config.codec)

        # Non-parameter runtime state (underscore-prefixed so excluded from parameters())
        self._eos = int(config.codec_ids["eos"])
        vocab = config.talker.vocab
        lo, hi = config.suppressed
        sup = np.zeros(vocab, dtype=bool)
        sup[lo:hi] = True
        sup[self._eos] = False
        self._suppress = mx.array(sup)
        self._eos_col = mx.array(np.arange(vocab) == self._eos)
        self._pad_embed: Optional[mx.array] = None
        self._predictors: Dict[Tuple[float, int], Callable] = {}
        self._compile_predictor = True
        self._tokenizer: Optional[Tokenizer] = None
        self._frontend: Optional[FrontEnd] = None

    @property
    def sample_rate(self) -> int:
        return self.config.sample_rate

    @property
    def model_type(self) -> str:
        return self.config.model_type

    @property
    def voices(self) -> List[str]:
        return [v["name"] for v in self.config.voices]

    @property
    def languages(self) -> List[str]:
        return sorted(self.config.languages)

    @property
    def styles(self) -> List[str]:
        return list(self.config.styles)

    @property
    def tags(self) -> List[str]:
        return list(self.config.tags)

    @staticmethod
    def cast_predicate(key: str) -> bool:
        # The codec uses distinct convolution layouts for its FP32 head and FP16 body.
        return not key.startswith("decoder.")

    def model_quant_predicate(self, path: str, module: nn.Module) -> bool:
        if path.startswith("decoder"):
            return False
        return isinstance(module, nn.Linear)

    def model_load_quant_predicate(self, path: str, module: nn.Module) -> bool:
        return not path.startswith("decoder")

    def _model_dtype(self) -> mx.Dtype:
        if isinstance(self.codec_emb, LowRankEmbedding):
            return self.codec_emb.embed.weight.dtype
        return self.codec_emb.weight.dtype

    def _reconcile_linear(
        self,
        parent: nn.Module,
        attr: str,
        weights: Dict[str, mx.array],
        raw_prefix: str,
        has_bias: bool = False,
    ) -> None:
        if f"{raw_prefix}.U" in weights and f"{raw_prefix}.V" in weights:
            u_w, v_w = weights[f"{raw_prefix}.U"], weights[f"{raw_prefix}.V"]
            out_dim, rank = u_w.shape
            in_dim = v_w.shape[1]
            cur = getattr(parent, attr)
            bias_flag = has_bias or (f"{raw_prefix}.b" in weights)
            if not (
                isinstance(cur, LowRankLinear)
                and cur.u.weight.shape == (out_dim, rank)
                and cur.v.weight.shape == (rank, in_dim)
                and (("bias" in cur.u) == bias_flag)
            ):
                setattr(
                    parent,
                    attr,
                    LowRankLinear(in_dim, out_dim, rank, bias=bias_flag),
                )
        elif f"{raw_prefix}.W" in weights:
            w = weights[f"{raw_prefix}.W"]
            out_dim, in_dim = w.shape
            bias_flag = has_bias or (f"{raw_prefix}.b" in weights)
            cur = getattr(parent, attr)
            if not (
                isinstance(cur, nn.Linear)
                and cur.weight.shape == (out_dim, in_dim)
                and (("bias" in cur) == bias_flag)
            ):
                setattr(parent, attr, nn.Linear(in_dim, out_dim, bias=bias_flag))

    def _reconcile_embedding(
        self,
        parent: nn.Module,
        attr: str,
        weights: Dict[str, mx.array],
        raw_prefix: str,
    ) -> None:
        if f"{raw_prefix}.A" in weights and f"{raw_prefix}.B" in weights:
            a_w, b_w = weights[f"{raw_prefix}.A"], weights[f"{raw_prefix}.B"]
            num_emb, rank = a_w.shape
            out_dim = b_w.shape[1]
            cur = getattr(parent, attr)
            if not (
                isinstance(cur, LowRankEmbedding)
                and cur.embed.weight.shape == (num_emb, rank)
                and cur.proj.weight.shape == (out_dim, rank)
            ):
                setattr(parent, attr, LowRankEmbedding(num_emb, out_dim, rank))
        elif f"{raw_prefix}.W" in weights:
            w = weights[f"{raw_prefix}.W"]
            num_emb, out_dim = w.shape
            cur = getattr(parent, attr)
            if not (
                isinstance(cur, nn.Embedding) and cur.weight.shape == (num_emb, out_dim)
            ):
                setattr(parent, attr, nn.Embedding(num_emb, out_dim))

    def _reconcile_list_embedding(
        self,
        items: List[nn.Module],
        idx: int,
        weights: Dict[str, mx.array],
        raw_prefix: str,
    ) -> None:
        if f"{raw_prefix}.A" in weights and f"{raw_prefix}.B" in weights:
            a_w, b_w = weights[f"{raw_prefix}.A"], weights[f"{raw_prefix}.B"]
            num_emb, rank = a_w.shape
            out_dim = b_w.shape[1]
            cur = items[idx]
            if not (
                isinstance(cur, LowRankEmbedding)
                and cur.embed.weight.shape == (num_emb, rank)
                and cur.proj.weight.shape == (out_dim, rank)
            ):
                items[idx] = LowRankEmbedding(num_emb, out_dim, rank)
        elif f"{raw_prefix}.W" in weights:
            w = weights[f"{raw_prefix}.W"]
            num_emb, out_dim = w.shape
            cur = items[idx]
            if not (
                isinstance(cur, nn.Embedding) and cur.weight.shape == (num_emb, out_dim)
            ):
                items[idx] = nn.Embedding(num_emb, out_dim)

    def _reconcile_list_linear(
        self,
        items: List[nn.Module],
        idx: int,
        weights: Dict[str, mx.array],
        raw_prefix: str,
    ) -> None:
        if f"{raw_prefix}.U" in weights and f"{raw_prefix}.V" in weights:
            u_w, v_w = weights[f"{raw_prefix}.U"], weights[f"{raw_prefix}.V"]
            out_dim, rank = u_w.shape
            in_dim = v_w.shape[1]
            bias_flag = f"{raw_prefix}.b" in weights
            cur = items[idx]
            if not (
                isinstance(cur, LowRankLinear)
                and cur.u.weight.shape == (out_dim, rank)
                and cur.v.weight.shape == (rank, in_dim)
                and (("bias" in cur.u) == bias_flag)
            ):
                items[idx] = LowRankLinear(in_dim, out_dim, rank, bias=bias_flag)
        elif f"{raw_prefix}.W" in weights:
            w = weights[f"{raw_prefix}.W"]
            out_dim, in_dim = w.shape
            bias_flag = f"{raw_prefix}.b" in weights
            cur = items[idx]
            if not (
                isinstance(cur, nn.Linear)
                and cur.weight.shape == (out_dim, in_dim)
                and (("bias" in cur) == bias_flag)
            ):
                items[idx] = nn.Linear(in_dim, out_dim, bias=bias_flag)

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        """Map raw Ekam/Libra-TTS keys (`model.safetensors` + `codec.safetensors`) to `nn.Module` keys.

        Already-sanitized checkpoints (e.g. from `mlx_audio.convert`) pass through unchanged.
        """
        self._predictors.clear()
        self._pad_embed = None
        self.decoder._compiled_step = None

        # Detect whether weights are already in nn.Module layout
        if any(
            k.startswith("talker.layers.") or k.startswith("decoder.") for k in weights
        ):
            # A converted folder may still hold the original codec.safetensors
            return {
                k: v for k, v in weights.items() if not k.startswith(("head.", "body."))
            }

        # Reconcile ranks / dense-vs-low-rank shapes if checkpoint differs from defaults
        self._reconcile_embedding(self, "text_emb", weights, "text_emb")
        self._reconcile_embedding(self, "codec_emb", weights, "codec_emb")
        self._reconcile_linear(self, "fc1", weights, "fc1", has_bias="fc1.b" in weights)
        self._reconcile_linear(self, "fc2", weights, "fc2", has_bias="fc2.b" in weights)
        self._reconcile_linear(
            self,
            "codec_head",
            weights,
            "codec_head",
            has_bias="codec_head.b" in weights,
        )
        if "pred_proj.W" in weights or "pred_proj.U" in weights:
            if self.pred_proj is None:
                self.pred_proj = nn.Linear(
                    self.config.talker.hidden, self.config.predictor.hidden, bias=True
                )
            self._reconcile_linear(
                self,
                "pred_proj",
                weights,
                "pred_proj",
                has_bias="pred_proj.b" in weights,
            )
        else:
            self.pred_proj = None

        for stack_name, stack in (
            ("talker", self.talker),
            ("predictor", self.predictor),
        ):
            for layer_idx, layer in enumerate(stack.layers):
                for proj in _PROJ_NAMES:
                    self._reconcile_linear(
                        layer, proj, weights, f"{stack_name}.{layer_idx}.{proj}"
                    )

        for i in range(len(self.pred_emb)):
            self._reconcile_list_embedding(self.pred_emb, i, weights, f"pred_emb.{i}")
        for i in range(len(self.pred_head)):
            self._reconcile_list_linear(self.pred_head, i, weights, f"pred_head.{i}")

        sanitized: Dict[str, mx.array] = {}
        for k, v in weights.items():
            # Codec weights: head.* -> decoder.head.*, body.* -> decoder.body.*
            if k.startswith("head.") or k.startswith("body."):
                sanitized[f"decoder.{k}"] = v
                continue

            parts = k.split(".")

            # talker.norm / predictor.norm
            if (
                len(parts) == 2
                and parts[0] in ("talker", "predictor")
                and parts[1] == "norm"
            ):
                sanitized[f"{parts[0]}.norm.weight"] = v
                continue

            # talker.{k}.* / predictor.{k}.*
            if (
                len(parts) >= 3
                and parts[0] in ("talker", "predictor")
                and parts[1].isdigit()
            ):
                stack_name, idx_str = parts[0], parts[1]
                if len(parts) == 3 and parts[2] in _NORM_NAMES:
                    sanitized[f"{stack_name}.layers.{idx_str}.{parts[2]}.weight"] = v
                    continue
                if len(parts) == 4 and parts[2] in _PROJ_NAMES:
                    proj, leaf = parts[2], parts[3]
                    base = f"{stack_name}.layers.{idx_str}.{proj}"
                    if leaf == "U":
                        sanitized[f"{base}.u.weight"] = v
                        continue
                    if leaf == "V":
                        sanitized[f"{base}.v.weight"] = v
                        continue
                    if leaf == "W":
                        sanitized[f"{base}.weight"] = v
                        continue
                    if leaf == "b":
                        has_uv = f"{stack_name}.{idx_str}.{proj}.U" in weights
                        sanitized[f"{base}.u.bias" if has_uv else f"{base}.bias"] = v
                        continue

            # text_emb / codec_emb
            if len(parts) == 2 and parts[0] in ("text_emb", "codec_emb"):
                name, leaf = parts
                if leaf == "A":
                    sanitized[f"{name}.embed.weight"] = v
                    continue
                if leaf == "B":
                    sanitized[f"{name}.proj.weight"] = v.T
                    continue
                if leaf == "W":
                    sanitized[f"{name}.weight"] = v
                    continue

            # fc1 / fc2 / codec_head / pred_proj
            if len(parts) == 2 and parts[0] in (
                "fc1",
                "fc2",
                "codec_head",
                "pred_proj",
            ):
                name, leaf = parts
                if leaf == "U":
                    sanitized[f"{name}.u.weight"] = v
                    continue
                if leaf == "V":
                    sanitized[f"{name}.v.weight"] = v
                    continue
                if leaf == "W":
                    sanitized[f"{name}.weight"] = v
                    continue
                if leaf == "b":
                    has_uv = f"{name}.U" in weights
                    sanitized[f"{name}.u.bias" if has_uv else f"{name}.bias"] = v
                    continue

            # pred_emb.{i}.{A,B,W}
            if len(parts) == 3 and parts[0] == "pred_emb" and parts[1].isdigit():
                idx_str, leaf = parts[1], parts[2]
                if leaf == "A":
                    sanitized[f"pred_emb.{idx_str}.embed.weight"] = v
                    continue
                if leaf == "B":
                    sanitized[f"pred_emb.{idx_str}.proj.weight"] = v.T
                    continue
                if leaf == "W":
                    sanitized[f"pred_emb.{idx_str}.weight"] = v
                    continue

            # pred_head.{i}.{U,V,W,b}
            if len(parts) == 3 and parts[0] == "pred_head" and parts[1].isdigit():
                idx_str, leaf = parts[1], parts[2]
                if leaf == "U":
                    sanitized[f"pred_head.{idx_str}.u.weight"] = v
                    continue
                if leaf == "V":
                    sanitized[f"pred_head.{idx_str}.v.weight"] = v
                    continue
                if leaf == "W":
                    sanitized[f"pred_head.{idx_str}.weight"] = v
                    continue
                if leaf == "b":
                    has_uv = f"pred_head.{idx_str}.U" in weights
                    sanitized[
                        (
                            f"pred_head.{idx_str}.u.bias"
                            if has_uv
                            else f"pred_head.{idx_str}.bias"
                        )
                    ] = v
                    continue

            sanitized[k] = v

        return sanitized

    @classmethod
    def post_load_hook(
        cls, model: "Model", model_path: Path, lazy: bool = False
    ) -> "Model":
        model.config.model_path = str(model_path)
        tok_file = Path(model_path) / "tokenizer.json"
        if tok_file.is_file():
            model._tokenizer = Tokenizer(model.config)
            model._frontend = _SafeFrontEnd(model.config, model._tokenizer)
        if not lazy:
            model._pad_embed = model.text_embed(
                mx.array([model.config.tokens["tts_pad"]])
            )[0]
            mx.eval(model._pad_embed)
        return model

    def _get_pad_embed(self) -> mx.array:
        if self._pad_embed is None:
            self._pad_embed = self.text_embed(
                mx.array([self.config.tokens["tts_pad"]])
            )[0]
            mx.eval(self._pad_embed)
        return self._pad_embed

    def text_embed(self, ids: mx.array) -> mx.array:
        h = _linear_add_bias(self.fc1, self.text_emb(ids))
        return _linear_add_bias(self.fc2, h * mx.sigmoid(h))

    def _proj(self, x: mx.array) -> mx.array:
        return _linear_add_bias(self.pred_proj, x) if self.pred_proj is not None else x

    def _predictor_fn(self, temp: float, top_k: int) -> Callable:
        key = (temp, top_k)
        if key not in self._predictors:

            def _fn(h, c0, sd, fr):
                return self._predict(h, c0, sd, fr, temp, top_k)

            self._predictors[key] = mx.compile(_fn) if self._compile_predictor else _fn
        return self._predictors[key]

    def _predict(
        self,
        h_last: mx.array,
        c0: mx.array,
        seeds: mx.array,
        frame: mx.array,
        temp: float,
        top_k: int,
    ) -> mx.array:
        """Predict the residual codes of one frame from talker state and first code."""
        pred = self.predictor
        n_groups = self.config.num_code_groups
        x = self._proj(mx.stack([h_last, self.codec_emb(c0)], axis=1))
        kc: List[Optional[mx.array]] = [None] * len(pred.layers)
        vc: List[Optional[mx.array]] = [None] * len(pred.layers)

        def _make_kvw(idx: int):
            def _kvw(k: mx.array, v: mx.array) -> Tuple[mx.array, mx.array]:
                if kc[idx] is None:
                    kc[idx], vc[idx] = k, v
                else:
                    kc[idx] = mx.concatenate([kc[idx], k], axis=2)
                    vc[idx] = mx.concatenate([vc[idx], v], axis=2)
                return kc[idx], vc[idx]

            return _kvw

        for i, layer in enumerate(pred.layers):
            x = layer.call_with_cache(x, 0, _make_kvw(i), "causal")
        h = pred.norm(x[:, -1])
        codes = [c0]
        for g in range(1, n_groups):
            lg = self.pred_head[g - 1](h).astype(mx.float32)
            cg = _sample_code(lg, temp, top_k, seeds, frame, g)
            codes.append(cg)
            if g == n_groups - 1:
                break
            x = self._proj(self.pred_emb[g - 1](cg))[:, None]
            for i, layer in enumerate(pred.layers):
                x = layer.call_with_cache(x, g + 1, _make_kvw(i), None)
            h = pred.norm(x[:, -1])
        return mx.stack(codes, axis=1)

    def _embed_prompt(self, prompt: Prompt) -> mx.array:
        dt = self._model_dtype()
        ti = mx.array(prompt.text_ids[None])
        tm = mx.array(prompt.text_mask[None])[..., None].astype(dt)
        ci = mx.array(prompt.codec_ids[None])
        cm = mx.array(prompt.codec_mask[None])[..., None].astype(dt)
        return self.text_embed(ti) * tm + self.codec_emb(ci) * cm

    def _iter_frames(
        self,
        prompt: Prompt,
        seed: int,
        max_frames: int,
        sampling: SamplingConfig,
    ) -> Generator[np.ndarray, None, None]:
        """Generate one utterance's codec frames `[G]` (int16) one step at a time."""
        talker = self.talker
        p_len = len(prompt)
        cap = min(max_frames, self.config.max_frames)
        if cap <= 0:
            return

        total_cap = int(((p_len + cap + 1 + 63) // 64) * 64)
        dt = self._model_dtype()
        kc = [
            mx.zeros((1, talker.n_kv, total_cap, talker.head_dim), dtype=dt)
            for _ in talker.layers
        ]
        vc = [
            mx.zeros((1, talker.n_kv, total_cap, talker.head_dim), dtype=dt)
            for _ in talker.layers
        ]

        # Prefill
        x = self._embed_prompt(prompt)
        mask = mx.array(np.tril(np.ones((p_len, p_len), dtype=bool))[None, None])
        ks: List[Optional[mx.array]] = [None] * len(talker.layers)
        vs: List[Optional[mx.array]] = [None] * len(talker.layers)

        def _make_pre(idx: int):
            def _kv_pre(k: mx.array, v: mx.array) -> Tuple[mx.array, mx.array]:
                ks[idx], vs[idx] = k, v
                return k, v

            return _kv_pre

        for i, layer in enumerate(talker.layers):
            x = layer.call_with_cache(x, 0, _make_pre(i), mask)
        h_last = talker.norm(x)[:, -1]
        for i in range(len(talker.layers)):
            kc[i][:, :, :p_len, :] = ks[i]
            vc[i][:, :, :p_len, :] = vs[i]

        seen = mx.zeros((1, self.config.talker.vocab), dtype=mx.bool_)
        seed_arr = mx.array(np.array([seed & 0xFFFFFFFF], dtype=np.uint32))
        predict = self._predictor_fn(sampling.sub_temperature, sampling.sub_top_k)
        rp = sampling.repetition_penalty
        pad_embed = self._get_pad_embed()
        n_groups = self.config.num_code_groups

        for frame_idx in range(cap):
            fr = mx.array(np.array([frame_idx], dtype=np.int32))
            lg = self.codec_head(h_last).astype(mx.float32)
            if rp != 1.0:
                lg = mx.where(seen, mx.where(lg < 0, lg * rp, lg / rp), lg)
            lg = mx.where(
                (fr < sampling.min_new_frames)[:, None] & self._eos_col[None, :],
                -mx.inf,
                lg,
            )
            lg = mx.where(self._suppress[None, :], -mx.inf, lg)
            c0 = _sample_code(lg, sampling.temperature, sampling.top_k, seed_arr, fr, 0)
            is_eos = c0 == self._eos
            c0_safe = mx.where(is_eos, 0, c0)
            codes = predict(h_last, c0_safe, seed_arr, fr)
            seen = mx.put_along_axis(
                seen, c0_safe[:, None].astype(mx.int32), mx.array(True), axis=1
            )

            pos_int = p_len + frame_idx
            pos = mx.array(np.array([pos_int], dtype=np.int32))
            e = self.codec_emb(codes[:, 0])
            for g in range(n_groups - 1):
                e = e + self.pred_emb[g](codes[:, g + 1])
            x = (e + pad_embed)[:, None]
            s_used = int(min(total_cap, ((pos_int + 1 + 63) // 64) * 64))
            step_mask = (mx.arange(s_used)[None, :] <= pos[:, None])[:, None, None, :]
            idx_arr = mx.broadcast_to(
                pos[:, None, None, None], (1, talker.n_kv, 1, talker.head_dim)
            )

            def _make_step(layer_i: int):
                def _kv_step(k: mx.array, v: mx.array) -> Tuple[mx.array, mx.array]:
                    kc[layer_i] = mx.put_along_axis(kc[layer_i], idx_arr, k, axis=2)
                    vc[layer_i] = mx.put_along_axis(vc[layer_i], idx_arr, v, axis=2)
                    return kc[layer_i][:, :, :s_used], vc[layer_i][:, :, :s_used]

                return _kv_step

            for i, layer in enumerate(talker.layers):
                x = layer.call_with_cache(x, pos, _make_step(i), step_mask)
            h_last = talker.norm(x[:, 0])

            mx.eval(codes, is_eos, h_last, seen, kc, vc)
            if bool(is_eos[0].item()):
                break
            yield np.asarray(codes[0], dtype=np.int16)

    def generate_codes(
        self,
        prompt: Prompt,
        seed: int = 0,
        max_frames: Optional[int] = None,
        sampling: Optional[SamplingConfig] = None,
    ) -> np.ndarray:
        """Generate all codec frames `[T, num_code_groups]` (int16, EOS excluded) for one prompt."""
        s = sampling or self.config.sampling
        cap = self.config.max_frames if max_frames is None else max_frames
        frames = list(self._iter_frames(prompt, seed, cap, s))
        if not frames:
            return np.zeros((0, self.config.num_code_groups), dtype=np.int16)
        return np.stack(frames, axis=0)

    def _make_result(
        self,
        audio_arr: mx.array,
        segment_idx: int,
        token_count: int,
        elapsed: float,
        is_streaming_chunk: bool,
        is_final_chunk: bool,
    ) -> GenerationResult:
        samples = int(audio_arr.shape[0])
        audio_seconds = samples / float(self.sample_rate) if samples else 0.0
        rtf = elapsed / audio_seconds if audio_seconds > 0 else 0.0
        toks_per_sec = token_count / elapsed if elapsed > 0 else 0.0
        samples_per_sec = samples / elapsed if elapsed > 0 else 0.0
        peak_gb = mx.get_peak_memory() / 1e9
        return GenerationResult(
            audio=audio_arr,
            samples=samples,
            sample_rate=self.sample_rate,
            segment_idx=segment_idx,
            token_count=token_count,
            audio_duration=_format_duration(audio_seconds),
            real_time_factor=rtf,
            prompt={
                "tokens": token_count,
                "tokens-per-sec": toks_per_sec,
            },
            audio_samples={
                "samples": samples,
                "samples-per-sec": samples_per_sec,
            },
            processing_time_seconds=elapsed,
            peak_memory_usage=peak_gb,
            is_streaming_chunk=is_streaming_chunk,
            is_final_chunk=is_final_chunk,
        )

    def generate(
        self,
        text: str,
        voice: Optional[str] = None,
        lang_code: Optional[str] = "auto",
        style: Optional[str] = None,
        instruct: Optional[str] = None,
        pace: Optional[str] = None,
        speed: float = 1.0,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        repetition_penalty: Optional[float] = None,
        sub_temperature: Optional[float] = None,
        sub_top_k: Optional[int] = None,
        min_new_frames: Optional[int] = None,
        max_tokens: Optional[int] = None,
        seed: int = 0,
        stream: bool = False,
        streaming_interval: float = 2.0,
        verbose: bool = False,
        **kwargs,
    ) -> Generator[GenerationResult, None, None]:
        """Generate 24 kHz speech from text, yielding `GenerationResult` per utterance or chunk."""
        del kwargs, verbose
        if speed not in (None, 1.0):
            raise ValueError(
                "Libra-TTS has no speed control; use pace='slow' or pace='fast' with a style."
            )
        if self._tokenizer is None or self._frontend is None:
            raise ValueError(
                "Tokenizer and front-end are not loaded. Call post_load_hook or load via mlx_audio.tts.utils.load."
            )

        voice_name = voice or self.config.default_voice
        self.config.voice_id(voice_name)  # validate eagerly

        effective_style = style if style is not None else instruct
        instruction = self.config.style_text(effective_style, pace)
        style_ids = (
            self._tokenizer.encode_style(instruction)
            if instruction is not None
            else None
        )

        if lang_code is None or lang_code.strip().lower() == "auto":
            runs = language_runs(text)
        else:
            norm_lang = self.config.normalize_language(lang_code)
            runs = [(norm_lang, text)]

        utts = [(lg, u) for lg, t in runs for u in self._frontend.utterances(t, lg)]
        if not utts:
            return

        base_s = self.config.sampling
        sampling = SamplingConfig(
            temperature=base_s.temperature if temperature is None else temperature,
            top_k=base_s.top_k if top_k is None else top_k,
            repetition_penalty=(
                base_s.repetition_penalty
                if repetition_penalty is None
                else repetition_penalty
            ),
            min_new_frames=(
                base_s.min_new_frames if min_new_frames is None else min_new_frames
            ),
            sub_temperature=(
                base_s.sub_temperature if sub_temperature is None else sub_temperature
            ),
            sub_top_k=base_s.sub_top_k if sub_top_k is None else sub_top_k,
        )

        prompts = [
            build_prompt(
                self.config,
                self._frontend.encode(u, lg),
                voice_name,
                lg,
                style_ids,
            )
            for lg, u in utts
        ]
        est_frames = [
            len(u)
            / self.config.language(lg)["chars_per_second"]
            * self.config.frame_rate
            for lg, u in utts
        ]
        caps = [min(self.config.max_frames, int(e * 2.5) + 75) for e in est_frames]
        if max_tokens is not None:
            caps = [min(c, max_tokens) for c in caps]
        seeds = [(seed * 1000003 + 7919 * i) & 0x7FFFFFFF for i in range(len(utts))]

        samples_per_frame = int(round(self.sample_rate / self.config.frame_rate))
        chunk_frames = max(1, int(round(streaming_interval * self.config.frame_rate)))
        # Keep enough undecoded frames to inspect the entire gap and blip at EOS.
        tail_frames = math.ceil(
            (_BLIP_GAP_S + _BLIP_MAX_S + _BLIP_MARGIN_S + _BLIP_WINDOW_S)
            * self.config.frame_rate
        )
        need_silent = max(1, int(round(3.5 * self.config.frame_rate)))
        silence_thr = 10 ** (-50.0 / 10.0)

        for seg_idx, (prompt, est, cap, utt_seed) in enumerate(
            zip(prompts, est_frames, caps, seeds)
        ):
            t0 = time.perf_counter()
            if not stream:
                codes = self.generate_codes(prompt, utt_seed, cap, sampling)
                wav = self.decoder.decode(codes)
                wav = trim_end_blip(
                    end_run_on(wav, est, self.sample_rate, self.config.frame_rate),
                    self.sample_rate,
                )
                audio = mx.array(wav, dtype=mx.float32)
                elapsed = time.perf_counter() - t0
                yield self._make_result(
                    audio,
                    segment_idx=seg_idx,
                    token_count=int(codes.shape[0]),
                    elapsed=elapsed,
                    is_streaming_chunk=False,
                    is_final_chunk=False,
                )
                continue

            # Streaming path: decode causally in chunks of `chunk_frames` as frames arrive
            last_segment = seg_idx == len(prompts) - 1
            dec_state = self.decoder.initial_state()
            pending: List[np.ndarray] = []
            decoded_frames = 0
            total_frames = 0
            voiced = False
            prior_speech = False
            silent_run = 0
            chunk_t0 = t0

            for frame_codes in self._iter_frames(prompt, utt_seed, cap, sampling):
                pending.append(frame_codes)
                total_frames += 1
                if len(pending) >= chunk_frames + tail_frames:
                    batch_codes = np.stack(pending[:chunk_frames], axis=0)
                    pending = pending[chunk_frames:]
                    wav_chunk, dec_state = self.decoder.decode_chunk(
                        dec_state, batch_codes, decoded_frames
                    )
                    decoded_frames += len(batch_codes)

                    # A long pause can put all preceding speech outside the tail.
                    if not prior_speech:
                        win = round(_BLIP_WINDOW_S * self.sample_rate)
                        prior_speech = bool(
                            np.any(_moving_rms(wav_chunk, win) > _BLIP_RMS)
                        )

                    # Online run-on silence check
                    stop_run_on = False
                    n_fr = len(wav_chunk) // samples_per_frame
                    if n_fr > 0:
                        loud = (
                            np.square(
                                wav_chunk[: n_fr * samples_per_frame]
                                .reshape(n_fr, samples_per_frame)
                                .astype(np.float64)
                            ).mean(1)
                            > silence_thr
                        )
                        for fi, is_loud in enumerate(loud):
                            global_fi = decoded_frames - n_fr + fi + 1
                            if is_loud:
                                voiced, silent_run = True, 0
                            elif voiced:
                                silent_run += 1
                                if silent_run >= need_silent and global_fi >= 0.3 * est:
                                    stop_run_on = True
                                    break

                    audio = mx.array(wav_chunk, dtype=mx.float32)
                    elapsed = time.perf_counter() - chunk_t0
                    chunk_t0 = time.perf_counter()
                    yield self._make_result(
                        audio,
                        segment_idx=seg_idx,
                        token_count=len(batch_codes),
                        elapsed=elapsed,
                        is_streaming_chunk=True,
                        is_final_chunk=stop_run_on and last_segment,
                    )
                    if stop_run_on:
                        pending.clear()
                        break

            if pending:
                batch_codes = np.stack(pending, axis=0)
                wav_tail, dec_state = self.decoder.decode_chunk(
                    dec_state, batch_codes, decoded_frames
                )
                wav_tail = trim_end_blip(
                    wav_tail, self.sample_rate, prior_speech=prior_speech
                )
                chunk_samples = chunk_frames * samples_per_frame
                for offset in range(0, len(wav_tail), chunk_samples):
                    end = offset + chunk_samples
                    last = end >= len(wav_tail)
                    # Count any frames removed by trimming on the last chunk.
                    count = (
                        len(batch_codes) - offset // samples_per_frame
                        if last
                        else chunk_frames
                    )
                    audio = mx.array(wav_tail[offset:end], dtype=mx.float32)
                    elapsed = time.perf_counter() - chunk_t0
                    chunk_t0 = time.perf_counter()
                    yield self._make_result(
                        audio,
                        segment_idx=seg_idx,
                        token_count=count,
                        elapsed=elapsed,
                        is_streaming_chunk=True,
                        is_final_chunk=last_segment and last,
                    )
            elif total_frames == 0 and last_segment:
                elapsed = time.perf_counter() - chunk_t0
                yield self._make_result(
                    mx.zeros((0,), dtype=mx.float32),
                    segment_idx=seg_idx,
                    token_count=0,
                    elapsed=elapsed,
                    is_streaming_chunk=True,
                    is_final_chunk=True,
                )
