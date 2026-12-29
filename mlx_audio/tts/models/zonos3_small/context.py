# Adapted from Zyphra's ZONOS3-Small inference engine (Apache-2.0):
# https://github.com/Zyphra/ZONOS3-Small
"""Audio context: 44.1 kHz waveform -> 15 Hz latents -> compressed prompt rows."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
from mlx import nn

from ..zonos3.codec import sinc_resample
from .config import LMConfig

_QUERY_BLOCK = 512


def _rope(x: mx.array, offset: int = 0, base: float = 10000.0) -> mx.array:
    return mx.fast.rope(
        x, x.shape[-1], traditional=True, base=base, scale=1.0, offset=offset
    )


# ---------------------------------------------------------------- wave encoder
def sinc_kernel(orig: int, new: int, lowpass_width: int, rolloff: float):
    """torchaudio's Hann-windowed sinc kernel ``[new, 2 * width + orig]`` and its width."""
    base = min(orig, new) * rolloff
    width = math.ceil(lowpass_width * orig / base)
    idx = np.arange(-width, width + orig, dtype=np.float64)[None] / orig
    t = (np.arange(0, -new, -1, dtype=np.float64)[:, None] / new + idx) * base
    t = np.clip(t, -lowpass_width, lowpass_width)
    window = np.cos(t * math.pi / lowpass_width / 2) ** 2
    return (np.sinc(t) * window * base / orig).astype(np.float32), width


class WaveLayer(nn.Module):
    def __init__(self, width: int, ffn: int, heads: int, context: int, lookahead: int):
        super().__init__()
        self.heads, self.context, self.lookahead = heads, context, lookahead
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.attention_out = nn.Linear(width, width, bias=False)
        self.ffn_in = nn.Linear(width, ffn, bias=False)
        self.ffn_out = nn.Linear(ffn, width, bias=False)
        self.attention_scale = mx.ones((width,))
        self.ffn_scale = mx.ones((width,))

    def _attend(self, x: mx.array) -> mx.array:
        """Each token sees ``context - 1`` tokens back and ``lookahead`` ahead."""
        n, width = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .reshape(n, 3, self.heads, width // self.heads)
            .transpose(1, 2, 0, 3)[:, None]
        )
        out = []
        for a in range(0, n, _QUERY_BLOCK):
            b = min(n, a + _QUERY_BLOCK)
            lo, hi = max(0, a - self.context + 1), min(n, b + self.lookahead)
            distance = mx.arange(a, b)[:, None] - mx.arange(lo, hi)[None]
            out.append(
                mx.fast.scaled_dot_product_attention(
                    # rotary phases are relative, so count from the window start
                    _rope(q[:, :, a:b], a - lo),
                    _rope(k[:, :, lo:hi]),
                    v[:, :, lo:hi],
                    scale=(width // self.heads) ** -0.5,
                    mask=(distance >= -self.lookahead) & (distance < self.context),
                )
            )
        out = mx.concatenate(out, axis=2)[0].swapaxes(0, 1).reshape(n, width)
        return self.attention_out(out)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.attention_scale * self._attend(x)
        return x + self.ffn_scale * self.ffn_out(nn.gelu(self.ffn_in(self.norm2(x))))


class WaveStage(nn.Module):
    def __init__(self, spec: dict, lookahead: int):
        super().__init__()
        width = spec["width"]
        if spec["input_width"]:
            self.input_proj = nn.Linear(spec["input_width"], width, bias=False)
        self.layers = [
            WaveLayer(width, spec["ffn"], spec["heads"], spec["context"], lookahead)
            for _ in range(spec["layers"])
        ]
        self.output_proj = nn.Linear(width, spec["output_width"], bias=False)
        self.merge = spec["merge_after"]

    def __call__(self, x: mx.array) -> mx.array:
        if "input_proj" in self:
            x = self.input_proj(x)
        for layer in self.layers:
            x = layer(x)
            mx.eval(x)
        x = self.output_proj(x)
        width = x.shape[1]
        x = x.reshape(-1, self.merge, width).swapaxes(1, 2)
        return x.reshape(-1, self.merge * width)


class WaveEncoder(nn.Module):
    """Mono 44.1 kHz audio ``[samples]`` -> latents ``[ceil(samples / 2940), 1024]``."""

    def __init__(self, spec: dict):
        super().__init__()
        self.spec = spec
        self.stages = [WaveStage(s, spec["lookahead"]) for s in spec["stages"]]

    def __call__(self, audio: mx.array) -> mx.array:
        s = self.spec
        frame, internal = s["frame_samples"], s["internal_frame_samples"]
        frames = -(-audio.shape[0] // frame)
        # One silent frame before and at least two after, as in training.
        padded = mx.zeros(((frames + 3) * frame,), mx.float32)
        padded[frame : frame + audio.shape[0]] = audio.astype(mx.float32)
        rates = s["sample_rate"], s["internal_sample_rate"]
        orig, new = (r // math.gcd(*rates) for r in rates)
        kernel, width = sinc_kernel(
            orig, new, s["resample"]["lowpass_filter_width"], s["resample"]["rolloff"]
        )
        x = sinc_resample(padded, mx.array(kernel), orig, new, width)
        x = x[internal : (frames + 1) * internal].reshape(-1, s["patch_samples"])
        for stage in self.stages:
            x = stage(x)
        return x


# ---------------------------------------------------------- context compressor
class CompressorLayer(nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        d = c.refcomp_enc_dim
        self.head_dim = c.refcomp_enc_head_dim
        self.attention_norm = mx.ones((d,))
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.temperature = mx.ones((d // self.head_dim,))
        self.out_proj = nn.Linear(d, d, bias=False)
        self.ffn_norm = mx.ones((d,))
        self.ffn_in = nn.Linear(d, 2 * c.refcomp_enc_hidden, bias=False)
        self.ffn_out = nn.Linear(c.refcomp_enc_hidden, d, bias=False)


class ContextCompressor(nn.Module):
    """Groups of 2 (voices) or 4 (user audio) latent frames -> one prompt row."""

    def __init__(self, c: LMConfig):
        super().__init__()
        self.c = c
        self.proj = nn.Linear(c.refcomp_x * c.refcomp_latent_dim, c.dim)
        self.in_norm = mx.ones((c.refcomp_latent_dim,))
        self.in_proj = nn.Linear(c.refcomp_latent_dim, c.refcomp_enc_dim, bias=False)
        self.layers = [CompressorLayer(c) for _ in range(c.refcomp_enc_layers)]
        self.out_norm = mx.ones((c.refcomp_enc_dim,))
        self.out_proj1 = nn.Linear(c.refcomp_x * c.refcomp_enc_dim, c.dim, bias=False)
        self.out_proj2 = nn.Linear(c.dim, c.dim, bias=False)

    def _group(self, frames: mx.array, x: int) -> mx.array:
        """``[f, d]`` -> ``[ceil(f / x), refcomp_x * d]``, unused slots zero."""
        n, d = frames.shape
        rows = -(-n // x)
        frames = mx.pad(frames, [(0, rows * x - n), (0, 0)]).reshape(rows, x * d)
        return mx.pad(frames, [(0, 0), (0, (self.c.refcomp_x - x) * d)])

    def __call__(self, latents: mx.array, x: int) -> mx.array:
        """One clip's latents ``[f, latent_dim]`` -> rows ``[ceil(f / x), dim]``."""
        eps, theta = self.c.norm_eps, self.c.rope_theta
        dtype = self.in_proj.weight.dtype
        norm = lambda t, w: mx.fast.rms_norm(t, w.astype(t.dtype), eps)
        # Training rounded latents to bfloat16 before the projections.
        z = latents.astype(mx.bfloat16).astype(dtype)
        h = self.in_proj(norm(z, self.in_norm))
        n = h.shape[0]
        for layer in self.layers:
            hd = layer.head_dim
            q, k, v = (
                layer.qkv(norm(h, layer.attention_norm))
                .reshape(n, 3, -1, hd)
                .transpose(1, 2, 0, 3)[:, None]
            )
            temperature = mx.abs(layer.temperature)[:, None, None].astype(dtype)
            q = _rope(mx.fast.rms_norm(q, None, 1e-6) * temperature, base=theta)
            k = _rope(mx.fast.rms_norm(k, None, 1e-6), base=theta)
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd**-0.5)
            h = h + layer.out_proj(o[0].swapaxes(0, 1).reshape(n, -1))
            up, gate = mx.split(layer.ffn_in(norm(h, layer.ffn_norm)), 2, axis=-1)
            h = h + layer.ffn_out(up * nn.silu(gate))
        h = self._group(norm(h, self.out_norm), x)
        proj = self._group(z, x) @ self.proj.weight.T + self.proj.bias.astype(dtype)
        return proj + self.out_proj2(nn.gelu(self.out_proj1(h)))
