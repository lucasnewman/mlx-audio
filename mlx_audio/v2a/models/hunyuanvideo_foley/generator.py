"""HunyuanVideo-Foley generator (the flow-matching transformer) in MLX.

A port of ``hunyuanvideo_foley/models/hifi_foley.py`` (Tencent, Tencent Hunyuan
Community License). Parameter names match the PyTorch state dict, so converting
a checkpoint only reshapes the Conv1d kernels.

Numerics follow the PyTorch bf16-autocast path: matmuls in the weight dtype,
LayerNorm / RMSNorm / RoPE / softmax statistics in float32.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn


@dataclass
class FoleyConfig:
    depth_triple_blocks: int = 18
    depth_single_blocks: int = 36
    hidden_size: int = 1536
    num_heads: int = 12
    mlp_ratio: float = 4.0
    audio_vae_latent_dim: int = 128
    condition_dim: int = 768
    clip_dim: int = 768
    sync_feat_dim: int = 768
    clip_length: int = 64
    sync_length: int = 192
    rope_theta: float = 10000.0

    @classmethod
    def from_dict(cls, d: dict) -> "FoleyConfig":
        return cls(**{f: d[f] for f in cls.__dataclass_fields__ if f in d})


# ----------------------------------------------------------------------------- helpers


def layer_norm(x: mx.array, eps: float = 1e-6) -> mx.array:
    """LayerNorm without affine, statistics in float32 (autocast runs layer_norm in fp32)."""
    return mx.fast.layer_norm(x.astype(mx.float32), None, None, eps)


def modulate(x, shift, scale):
    return (
        x * (1 + scale[:, None]) + shift[:, None]
        if shift.ndim == 2
        else x * (1 + scale) + shift
    )


def gate(x, g):
    return x * (g[:, None] if g.ndim == 2 else g)


def rope_tables(n: int, dim: int, theta: float, scale: float = 1.0):
    """cos/sin of shape [n, dim] with each frequency repeated twice (interleaved pairs)."""
    freqs = (
        1.0
        / (theta ** (mx.arange(0, dim, 2, dtype=mx.float32)[: dim // 2] / dim))
        * scale
    )
    ang = mx.arange(n, dtype=mx.float32)[:, None] * freqs[None]
    cos, sin = mx.cos(ang), mx.sin(ang)
    return mx.repeat(cos, 2, axis=1), mx.repeat(sin, 2, axis=1)


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array, head_first: bool) -> mx.array:
    """x: [B, L, H, D] (or [B, H, L, D] if head_first). Pairs (2i, 2i+1) rotate together."""
    xf = x.astype(mx.float32)
    shape = xf.shape
    pairs = xf.reshape(*shape[:-1], -1, 2)
    rot = mx.stack([-pairs[..., 1], pairs[..., 0]], axis=-1).reshape(shape)
    if head_first:
        c, s = cos[None, None], sin[None, None]
    else:
        c, s = cos[None, :, None], sin[None, :, None]
    return (xf * c + rot * s).astype(x.dtype)


def sdpa(q, k, v):
    """q, k, v: [B, L, H, D] -> [B, L, H*D]."""
    q, k, v = (t.transpose(0, 2, 1, 3) for t in (q, k, v))
    o = mx.fast.scaled_dot_product_attention(
        q, k, v, scale=1.0 / math.sqrt(q.shape[-1])
    )
    b, h, l, d = o.shape
    return o.transpose(0, 2, 1, 3).reshape(b, l, h * d)


def nearest_exact(x: mx.array, size: int) -> mx.array:
    """F.interpolate(mode='nearest-exact') along axis 1 of [B, N, ...]."""
    n = x.shape[1]
    if n == size:
        return x
    idx = mx.minimum(
        mx.floor((mx.arange(size, dtype=mx.float32) + 0.5) * (n / size)), n - 1
    ).astype(mx.int32)
    return mx.take(x, idx, axis=1)


class RMSNorm(nn.Module):
    """Upstream RMSNorm (eps 1e-6, normalise in float32, then cast and scale)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        xf = x.astype(mx.float32)
        y = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)).astype(
            x.dtype
        )
        return y * self.weight


class TorchRMSNorm(RMSNorm):
    """torch.nn.RMSNorm(eps=None): eps is float32 machine epsilon (opmath type) even for bf16 input."""

    def __init__(self, dim: int):
        super().__init__(dim, eps=1.1920928955078125e-07)

    def __call__(self, x):
        xf = x.astype(mx.float32)
        y = xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + self.eps)
        return (y * self.weight.astype(mx.float32)).astype(x.dtype)


KEEP_FULL_PRECISION = (
    "time_in.",
    "final_layer.",
)  # tiny and sensitive: never quantized


def quantize_predicate(group_size: int):
    def pred(path: str, m) -> bool:
        return (
            isinstance(m, nn.Linear)
            and m.weight.shape[-1] % group_size == 0
            and not path.startswith(KEEP_FULL_PRECISION)
        )

    return pred


class SiLU(nn.Module):
    def __call__(self, x):
        return nn.silu(x)


def _unfold(x: mx.array, k: int, padding: int) -> mx.array:
    """[B, L, C] -> [B, L', k*C]: the k shifted views side by side (conv as one matmul)."""
    if k == 1 and padding == 0:
        return x
    xp = mx.pad(x, [(0, 0), (padding, padding), (0, 0)])
    n = xp.shape[1] - k + 1
    return mx.concatenate([xp[:, j : j + n] for j in range(k)], axis=-1)


class Conv1d(nn.Linear):
    """Channel-last Conv1d stored as a Linear over the unfolded input.

    weight: [out, k*in] = torch [out, in, k] transposed to [out, k, in] and flattened,
    so the layer quantizes like any Linear."""

    def __init__(self, cin, cout, k, padding=0, bias=True):
        super().__init__(k * cin, cout, bias=bias)
        self.k, self.padding = k, padding

    def __call__(self, x):
        return super().__call__(_unfold(x, self.k, self.padding))

    def to_quantized(self, group_size: int = 64, bits: int = 4, mode: str = "affine"):
        q = QuantizedConv1d.from_linear(self, group_size, bits, mode=mode)
        q.k, q.padding = self.k, self.padding
        return q


class QuantizedConv1d(nn.QuantizedLinear):
    def __call__(self, x):
        return super().__call__(_unfold(x, self.k, self.padding))


class ConvMLP(nn.Module):
    def __init__(self, dim, hidden, k=3, padding=1, multiple_of=256):
        super().__init__()
        hidden = int(2 * hidden / 3)
        hidden = multiple_of * ((hidden + multiple_of - 1) // multiple_of)
        self.w1 = Conv1d(dim, hidden, k, padding, bias=False)
        self.w2 = Conv1d(hidden, dim, k, padding, bias=False)
        self.w3 = Conv1d(dim, hidden, k, padding, bias=False)

    def __call__(self, x):
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def __call__(self, x):
        return self.fc2(nn.gelu_approx(self.fc1(x)))


class Modulate(nn.Module):
    def __init__(self, hidden, factor):
        super().__init__()
        self.linear = nn.Linear(hidden, factor * hidden)

    def __call__(self, x):
        return self.linear(nn.silu(x))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden, out):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, out, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)

    def __call__(self, x):
        return self.w2(nn.silu(self.w1(x)) * self.w3(x))


class ConditionProjection(nn.Module):
    def __init__(self, cin, hidden):
        super().__init__()
        self.linear_1 = nn.Linear(cin, hidden)
        self.linear_2 = nn.Linear(hidden, hidden)

    def __call__(self, x):
        return self.linear_2(nn.silu(self.linear_1(x)))


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = [nn.Linear(freq_dim, hidden), SiLU(), nn.Linear(hidden, hidden)]

    def __call__(self, t):
        half = self.freq_dim // 2
        freqs = mx.exp(-math.log(10000.0) * mx.arange(half, dtype=mx.float32) / half)
        args = t[:, None].astype(mx.float32) * freqs[None]
        # bias, not weight: a quantized weight is uint32
        emb = mx.concatenate([mx.cos(args), mx.sin(args)], axis=-1).astype(
            self.mlp[0].bias.dtype
        )
        for layer in self.mlp:
            emb = layer(emb)
        return emb


class FinalLayer(nn.Module):
    def __init__(self, hidden, out):
        super().__init__()
        self.linear = nn.Linear(hidden, out)
        self.adaLN_modulation = [SiLU(), nn.Linear(hidden, 2 * hidden)]

    def __call__(self, x, c):
        shift, scale = mx.split(self.adaLN_modulation[1](nn.silu(c)), 2, axis=-1)
        return self.linear(modulate(layer_norm(x), shift, scale).astype(x.dtype))


# ----------------------------------------------------------------------------- blocks


def interleave(x1, x2):
    """[B, N1, H, D] & [B, N2, H, D] -> [B, 2*N1, H, D], x2 resampled to N1 first."""
    b, n1, h, d = x1.shape
    x2 = nearest_exact(x2.reshape(b, x2.shape[1], h * d), n1).reshape(b, n1, h, d)
    return mx.stack([x1, x2], axis=2).reshape(b, 2 * n1, h, d)


def deinterleave(x, n1, n2):
    b, n, h, d = x.shape
    x = x.reshape(b, n1, 2, h, d)
    x1, x2 = x[:, :, 0], x[:, :, 1]
    if n2 != n1:
        x2 = nearest_exact(x2.reshape(b, n1, h * d), n2).reshape(b, n2, h, d)
    return x1, x2


class TwoStreamCABlock(nn.Module):
    def __init__(self, hidden, heads, mlp_ratio):
        super().__init__()
        self.heads = heads
        hd = hidden // heads
        mlp_hidden = int(hidden * mlp_ratio)
        self.audio_mod = Modulate(hidden, 9)
        self.audio_self_attn_qkv = nn.Linear(hidden, hidden * 3)
        self.audio_self_q_norm = RMSNorm(hd)
        self.audio_self_k_norm = RMSNorm(hd)
        self.audio_self_proj = nn.Linear(hidden, hidden)
        self.v_cond_mod = Modulate(hidden, 9)
        self.v_cond_attn_qkv = nn.Linear(hidden, hidden * 3)
        self.v_cond_attn_q_norm = RMSNorm(hd)
        self.v_cond_attn_k_norm = RMSNorm(hd)
        self.v_cond_self_proj = nn.Linear(hidden, hidden)
        self.audio_cross_q = nn.Linear(hidden, hidden)
        self.v_cond_cross_q = nn.Linear(hidden, hidden)
        self.text_cross_kv = nn.Linear(hidden, hidden * 2)
        self.audio_cross_q_norm = RMSNorm(hd)
        self.v_cond_cross_q_norm = RMSNorm(hd)
        self.text_cross_k_norm = RMSNorm(hd)
        self.audio_cross_proj = nn.Linear(hidden, hidden)
        self.v_cond_cross_proj = nn.Linear(hidden, hidden)
        self.audio_mlp = MLP(hidden, mlp_hidden)
        self.v_cond_mlp = MLP(hidden, mlp_hidden)

    def _heads(self, x, k):
        b, l, _ = x.shape
        x = x.reshape(b, l, k, self.heads, -1)
        return [x[:, :, i] for i in range(k)]

    def __call__(self, audio, cond, v_cond, vec, rope, cross_rope):
        dt = audio.dtype
        am = mx.split(self.audio_mod(vec), 9, axis=-1)
        vm = mx.split(self.v_cond_mod(vec), 9, axis=-1)

        # 1. joint self-attention over (visual, audio) with interleaved RoPE
        a_in = modulate(layer_norm(audio), am[0], am[1]).astype(dt)
        aq, ak, av = self._heads(self.audio_self_attn_qkv(a_in), 3)
        aq, ak = self.audio_self_q_norm(aq).astype(av.dtype), self.audio_self_k_norm(
            ak
        ).astype(av.dtype)
        v_in = modulate(layer_norm(v_cond), vm[0], vm[1]).astype(dt)
        vq, vk, vv = self._heads(self.v_cond_attn_qkv(v_in), 3)
        vq, vk = self.v_cond_attn_q_norm(vq).astype(vv.dtype), self.v_cond_attn_k_norm(
            vk
        ).astype(vv.dtype)
        na, nv = aq.shape[1], vq.shape[1]
        cos, sin = rope
        iq = apply_rope(interleave(aq, vq), cos, sin, head_first=False)
        ik = apply_rope(interleave(ak, vk), cos, sin, head_first=False)
        aq, vq = deinterleave(iq, na, nv)
        ak, vk = deinterleave(ik, na, nv)
        attn = sdpa(
            mx.concatenate([vq, aq], 1),
            mx.concatenate([vk, ak], 1),
            mx.concatenate([vv, av], 1),
        )
        v_attn, a_attn = attn[:, :nv], attn[:, nv:]
        audio = audio + gate(self.audio_self_proj(a_attn), am[2])
        v_cond = v_cond + gate(self.v_cond_self_proj(v_attn), vm[2])

        # 2. cross-attention to the text tokens
        a_in = modulate(layer_norm(audio), am[3], am[4]).astype(dt)
        v_in = modulate(layer_norm(v_cond), vm[3], vm[4]).astype(dt)
        b = audio.shape[0]
        aq = self.audio_cross_q_norm(
            self.audio_cross_q(a_in).reshape(b, na, self.heads, -1)
        )
        vq = self.v_cond_cross_q_norm(
            self.v_cond_cross_q(v_in).reshape(b, nv, self.heads, -1)
        )
        tk, tv = self._heads(self.text_cross_kv(cond), 2)
        tk = self.text_cross_k_norm(tk).astype(tv.dtype)
        aq = apply_rope(aq, *cross_rope(na), head_first=False)
        vq = apply_rope(vq, *cross_rope(nv), head_first=False)
        tk = apply_rope(tk, *cross_rope(tk.shape[1]), head_first=False)
        cross = sdpa(mx.concatenate([vq, aq], 1), tk, tv)
        v_cross, a_cross = cross[:, :nv], cross[:, nv:]
        audio = audio + gate(self.audio_cross_proj(a_cross), am[5])
        v_cond = v_cond + gate(self.v_cond_cross_proj(v_cross), vm[5])

        # 3. MLPs
        audio = audio + gate(
            self.audio_mlp(modulate(layer_norm(audio), am[6], am[7]).astype(dt)), am[8]
        )
        v_cond = v_cond + gate(
            self.v_cond_mlp(modulate(layer_norm(v_cond), vm[6], vm[7]).astype(dt)),
            vm[8],
        )
        return audio, v_cond


class SingleStreamBlock(nn.Module):
    def __init__(self, hidden, heads, mlp_ratio):
        super().__init__()
        self.heads = heads
        self.modulation = Modulate(hidden, 6)
        self.linear_qkv = nn.Linear(hidden, hidden * 3)
        self.linear1 = Conv1d(hidden, hidden, 3, padding=1)
        self.linear2 = ConvMLP(hidden, int(hidden * mlp_ratio), 3, 1)
        self.q_norm = TorchRMSNorm(hidden // heads)
        self.k_norm = TorchRMSNorm(hidden // heads)

    def __call__(self, x, cond, rope):
        dt = x.dtype
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mx.split(
            self.modulation(cond), 6, axis=-1
        )
        xn = (layer_norm(x) * (1 + scale_msa) + shift_msa).astype(dt)
        b, l, _ = x.shape
        # torch: "B L (H D K) -> B H L D K" — the q/k/v index is the fastest axis
        qkv = (
            self.linear_qkv(xn)
            .reshape(b, l, self.heads, -1, 3)
            .transpose(0, 2, 1, 3, 4)
        )
        q, k, v = qkv[..., 0], qkv[..., 1], qkv[..., 2]
        q, k = self.q_norm(q), self.k_norm(k)
        q = apply_rope(q, *rope, head_first=True)
        k = apply_rope(k, *rope, head_first=True)
        o = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=1.0 / math.sqrt(q.shape[-1])
        )
        o = o.transpose(0, 2, 1, 3).reshape(b, l, -1)
        x = x + gate(self.linear1(o), gate_msa)
        xn = (layer_norm(x) * (1 + scale_mlp) + shift_mlp).astype(dt)
        return x + gate(self.linear2(xn), gate_mlp)


# ----------------------------------------------------------------------------- model


class HunyuanVideoFoley(nn.Module):
    def __init__(self, cfg: FoleyConfig):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden_size
        self.audio_embedder = _PatchEmbed(cfg.audio_vae_latent_dim, h)
        self.visual_proj = SwiGLU(cfg.clip_dim, h, h)
        self.cond_in = ConditionProjection(cfg.condition_dim, h)
        self.time_in = TimestepEmbedder(h)
        self.sync_in = [
            nn.Linear(cfg.sync_feat_dim, h),
            SiLU(),
            ConvMLP(h, h * 4, k=1, padding=0),
        ]
        self.sync_pos_emb = mx.zeros((1, 1, 8, cfg.sync_feat_dim))
        self.triple_blocks = [
            TwoStreamCABlock(h, cfg.num_heads, cfg.mlp_ratio)
            for _ in range(cfg.depth_triple_blocks)
        ]
        self.single_blocks = [
            SingleStreamBlock(h, cfg.num_heads, cfg.mlp_ratio)
            for _ in range(cfg.depth_single_blocks)
        ]
        self.final_layer = FinalLayer(h, cfg.audio_vae_latent_dim)
        self.empty_clip_feat = mx.zeros((1, cfg.clip_dim))
        self.empty_sync_feat = mx.zeros((1, cfg.sync_feat_dim))
        self._rope_cache: dict = {}
        self.compute_dtype = mx.bfloat16

    def _rope(self, n):
        key = ("r", n)
        if key not in self._rope_cache:
            self._rope_cache[key] = rope_tables(
                n, self.cfg.hidden_size // self.cfg.num_heads, self.cfg.rope_theta
            )
        return self._rope_cache[key]

    def __call__(self, x, t, clip_feat, cond, sync_feat):
        """x: latents [B, 128, T]; t: [B] in 0..1000; clip_feat [B, Nv, 768]; cond [B, 77, 768];
        sync_feat [B, Ns, 768] (Ns divisible by 8). Returns the velocity [B, 128, T] (float32).
        """
        cfg = self.cfg
        b, _, tl = x.shape
        dt = self.compute_dtype
        vec = self.time_in(t)
        s = (
            sync_feat.reshape(b, sync_feat.shape[1] // 8, 8, cfg.sync_feat_dim)
            + self.sync_pos_emb
        )
        s = s.reshape(b, -1, cfg.sync_feat_dim).astype(dt)
        for layer in self.sync_in:
            s = layer(s)
        add_sync = nearest_exact(s, tl)
        cond = self.cond_in(cond.astype(dt))
        audio = self.audio_embedder(x.astype(dt))
        v_cond = self.visual_proj(clip_feat.astype(dt))
        rope = self._rope(audio.shape[1] * 2)
        for i, block in enumerate(self.triple_blocks):
            if i == 0:
                audio = audio + add_sync
            audio, v_cond = block(audio, cond, v_cond, vec, rope, self._rope)
        vec = add_sync + vec[:, None]
        rope = self._rope(audio.shape[1])
        h = audio
        for block in self.single_blocks:
            h = block(h, vec, rope)
        out = self.final_layer(h, vec)  # [B, T, 128]
        return out.transpose(0, 2, 1).astype(mx.float32)

    def empty_clip(self, b, n):
        return mx.broadcast_to(self.empty_clip_feat[None], (b, n, self.cfg.clip_dim))

    def empty_sync(self, b, n):
        return mx.broadcast_to(
            self.empty_sync_feat[None], (b, n, self.cfg.sync_feat_dim)
        )


class _PatchEmbed(nn.Module):
    def __init__(self, cin, hidden):
        super().__init__()
        self.proj = Conv1d(cin, hidden, 1)

    def __call__(self, x):  # [B, C, T] -> [B, T, H]
        return self.proj(x.transpose(0, 2, 1))
