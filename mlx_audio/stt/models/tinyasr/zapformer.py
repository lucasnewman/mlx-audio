"""Zapformer v10 encoder used by TinyASR's six-token-context packs."""

import math

import mlx.core as mx
import mlx.nn as nn

from .encoder import FeedForward, attention_scores, pad_time, split_heads


def angular_basis(length):
    """Fourier transform of 64 triangular filters at signed integer lags."""
    freqs = math.pi * 0.001 * (mx.exp(mx.arange(64) * (math.log(1001) / 63)) - 1)
    widths = freqs[1:] - freqs[:-1]
    t = mx.arange(1 - length, length, dtype=mx.float32)[:, None]
    phase = t * freqs
    left = t * mx.concatenate([widths[:1], widths])
    right = t * mx.concatenate([widths, widths[-1:]])

    # Factor out the centre phase. Half angles avoid subtracting nearly equal
    # cosines at small lags, where the original expression needs float64.
    def sinc(x):
        return mx.where(x == 0, 1.0, mx.sin(x) / x)

    width = left + right
    real = (
        left * mx.square(sinc(left / 2)) + right * mx.square(sinc(right / 2))
    ) / width
    imag = 2 * (sinc(right) - sinc(left)) / width
    real = mx.where(t == 0, 1.0, real)
    imag = mx.where(t == 0, 0.0, imag)
    c, s = mx.cos(phase), mx.sin(phase)
    return mx.concatenate([real * c - imag * s, real * s + imag * c], axis=-1)


class RMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = mx.ones((1,))
        self.eps = mx.ones((1,))

    def __call__(self, x):
        ms = mx.mean(mx.square(x), axis=-1, keepdims=True)
        return x * self.scale * mx.rsqrt(ms + mx.maximum(self.eps**2, 1e-12))


class CausalSequenceNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = mx.ones((1,))
        self.offset = mx.zeros((1,))
        self.ballast_rms = mx.ones((1,))
        self.ballast_frames = mx.ones((1,))

    def __call__(self, x):
        ballast = 100 * mx.abs(self.ballast_frames)
        energy = (
            mx.cumsum(mx.mean(mx.square(x), axis=-1)) + ballast * self.ballast_rms**2
        )
        length = mx.arange(1, x.shape[0] + 1) + ballast
        scale = self.scale * mx.sqrt(length / mx.maximum(energy, 1e-12)) + self.offset
        return x * scale[:, None]


class WeightedMean(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weights = mx.zeros((dim,))

    def __call__(self, x):
        count = mx.arange(1, x.shape[0] + 1)[:, None]
        return mx.cumsum(x, axis=0) / count * self.weights


class ZapAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.in_norm = RMSNorm()
        self.qkp_in_proj = nn.Linear(cfg.dim, cfg.heads * (2 * cfg.query + cfg.pos))
        self.rel_pos = nn.Linear(128, cfg.heads * cfg.pos, bias=False)
        width = cfg.heads * cfg.value
        self.vg_in_proj = nn.Linear(cfg.dim, 3 * width)
        self.weighted_mean = WeightedMean(width)
        self.out_proj = nn.Linear(width, cfg.dim)

    def __call__(self, original, x, basis, mask):
        cfg = self.cfg
        qkp = self.qkp_in_proj(self.in_norm(original))
        scores = attention_scores(qkp, self.rel_pos(basis), cfg, cfg.query**-0.5)
        if mask is not None:
            scores = mx.where(mask, scores, -1000)
        value, gate_in, gate_out = mx.split(self.vg_in_proj(x), 3, axis=-1)
        value = value * mx.sigmoid(gate_in)
        context = mx.softmax(scores, axis=-1) @ split_heads(value, cfg.heads)
        context = context.swapaxes(0, 1).flatten(1) + self.weighted_mean(value)
        return self.out_proj(context * mx.sigmoid(gate_out))


class ZapConvolution(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.in_proj = nn.Linear(cfg.dim, 2 * cfg.dim)
        self.depthwise_conv = nn.Conv1d(
            cfg.dim, cfg.dim, cfg.kernel, groups=cfg.dim, bias=False
        )
        self.weighted_mean = WeightedMean(cfg.dim)
        self.out_proj = nn.Linear(cfg.dim, cfg.dim)

    def __call__(self, x):
        value, gate = mx.split(self.in_proj(3 * x), 2, axis=-1)
        left = self.depthwise_conv.weight.shape[1] - 1
        y = self.depthwise_conv(mx.pad(value, [(left, 0), (0, 0)])[None])[0]
        y = (y + self.weighted_mean(value)) * mx.sigmoid(gate)
        return self.out_proj(nn.silu(y))


class ZapLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.self_attn = ZapAttention(cfg)
        self.feed_forward1 = FeedForward(cfg.dim, cfg.ff, nn.silu)
        if cfg.kernel:
            self.conv_module = ZapConvolution(cfg)
            self.feed_forward2 = FeedForward(cfg.dim, cfg.ff, nn.silu)
        self.norm = CausalSequenceNorm()

    def __call__(self, x, basis, mask):
        original = x
        x = x + self.feed_forward1(x)
        x = x + self.self_attn(original, x, basis, mask)
        if "conv_module" in self:
            x = x + self.conv_module(x)
            x = x + self.feed_forward2(x)
        return mx.clip(self.norm(original + 0.25 * (x - original)), -5, 5)


class ZapStack(nn.Module):
    def __init__(self, cfg, input_dim):
        super().__init__()
        self.width = cfg.factor * input_dim
        self.proj = nn.Linear(self.width, cfg.dim, bias=False)
        self.input_scale = mx.ones((1,))
        self.residual_scales = mx.ones((cfg.layers + 1,))
        self.layers = [ZapLayer(cfg) for _ in range(cfg.layers)]

    def __call__(self, x, chunk, left):
        projected = self.proj(x.reshape(-1, self.width))
        residual = self.residual_scales[0] * projected
        y = self.input_scale * projected
        basis = angular_basis(y.shape[0])
        mask = None
        if chunk:
            blocks = mx.arange(y.shape[0]) // (chunk * x.shape[1] // self.width)
            distance = blocks[:, None] - blocks[None, :]
            mask = (distance >= 0) & (distance <= left // chunk)
        for i, layer in enumerate(self.layers):
            y = layer(y, basis, mask)
            residual = residual + self.residual_scales[i + 1] * y
        # TZF already folds the projection scale into this tied matrix.
        return x + (residual @ self.proj.weight).reshape(x.shape)


class Zapformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config.stacks[0].dim
        self.pad_factor = math.lcm(
            config.output_factor, *(cfg.factor for cfg in config.stacks)
        )
        self.output_factor = config.output_factor
        self.encoders = [ZapStack(cfg, dim) for cfg in config.stacks]
        self.out_norm = RMSNorm()

    def __call__(self, x, chunk=0, left=0):
        n = (x.shape[0] + self.output_factor - 1) // self.output_factor
        x = pad_time(x, self.pad_factor)
        for encoder in self.encoders:
            x = encoder(x, chunk, left)
        return self.out_norm(x.reshape(-1, self.output_factor * x.shape[-1])[:n])
