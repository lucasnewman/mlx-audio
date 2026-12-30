# Copyright (c) 2026 Prince Canuma and contributors (https://github.com/Blaizzy/mlx-audio)
# Adapted from Meta FAIR Stem Fission (MIT License): https://github.com/facebookresearch/stem-fission

"""Time-frequency axial transformer separator for Meta FAIR Stem Fission."""

import math

import mlx.core as mx
import mlx.nn as nn

from .audio import istft_batch, periodic_hann_window, stft_batch
from .config import CHANNELS, HEAD_DIM, HOP_LENGTH, N_FFT, N_FREQS, SeparatorConfig
from .rotary import apply_rotary, rotary_embedding


class RMSNorm(nn.Module):
    """RMSNorm accumulating variance in float32 to prevent fp16/bf16 underflow at tiny eps."""

    def __init__(self, dim: int, eps: float = 1e-24) -> None:
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        x_f = x.astype(mx.float32)
        normed = x_f * mx.rsqrt(
            mx.mean(mx.square(x_f), axis=-1, keepdims=True) + self.eps
        )
        return normed.astype(x.dtype) * self.weight.astype(x.dtype)


class Attention(nn.Module):
    """Rotary self-attention with a sigmoid gate on each head's output."""

    def __init__(
        self, dim: int, heads: int, value_gain: bool, bias_length: int = 0
    ) -> None:
        super().__init__()
        self.heads = heads
        self.norm = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * heads * HEAD_DIM, bias=False)
        self.gate = nn.Linear(dim, heads)
        self.out = nn.Linear(heads * HEAD_DIM, dim, bias=False)
        self.value_gain = mx.zeros((heads, 1, 1)) if value_gain else None
        self.bias = mx.zeros((heads, bias_length, bias_length)) if bias_length else None

    def __call__(self, x: mx.array, rotary: tuple[mx.array, mx.array]) -> mx.array:
        x = self.norm(x)
        b, length, _ = x.shape
        qkv = self.qkv(x).reshape(b, length, 3, self.heads, HEAD_DIM)
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        mask = self.bias.astype(x.dtype) if self.bias is not None else None
        attended = mx.fast.scaled_dot_product_attention(
            apply_rotary(q, rotary),
            apply_rotary(k, rotary),
            v,
            scale=HEAD_DIM**-0.5,
            mask=mask,
        )
        if self.value_gain is not None:
            attended = attended + self.value_gain.astype(x.dtype) * v
        gated = attended.transpose(0, 2, 1, 3) * mx.sigmoid(self.gate(x))[..., None]
        return self.out(gated.reshape(b, length, -1))


class GatedConv(nn.Module):
    """Depthwise convolution along the sequence between two pointwise projections."""

    def __init__(self, dim: int, kernel_size: int) -> None:
        super().__init__()
        self.norm_in = RMSNorm(dim)
        self.proj_in = nn.Linear(dim, 2 * dim)
        self.conv = nn.Conv1d(
            dim, dim, kernel_size, padding=kernel_size // 2, groups=dim
        )
        self.norm_out = RMSNorm(dim)
        self.proj_out = nn.Linear(dim, dim)

    def __call__(self, x: mx.array) -> mx.array:
        h = self.proj_in(self.norm_in(x))
        half = h.shape[-1] // 2
        h = h[..., :half] * mx.sigmoid(h[..., half:])
        h = self.conv(h)
        return self.proj_out(nn.silu(self.norm_out(h)))


class FeedForward(nn.Module):
    """Matches PyTorch Sequential(RMSNorm, Linear, GELU, Linear) indices (0, 1, 3)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.layers = [
            RMSNorm(dim),
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return x


class TransformerBlock(nn.Module):
    """Residual attention, optional depthwise conv, feed-forward, and post-norm."""

    def __init__(
        self, config: SeparatorConfig, conv_kernel: int = 0, bias_length: int = 0
    ) -> None:
        super().__init__()
        dim = config.dim
        self.attention = Attention(dim, config.heads, config.value_gain, bias_length)
        self.conv = GatedConv(dim, conv_kernel) if conv_kernel else None
        self.feed_forward = FeedForward(dim)
        self.norm = RMSNorm(dim)

    def __call__(self, x: mx.array, rotary: tuple[mx.array, mx.array]) -> mx.array:
        x = x + self.attention(x, rotary)
        if self.conv is not None:
            x = x + self.conv(x)
        x = x + self.feed_forward(x)
        return self.norm(x)


class AxialLayer(nn.Module):
    """A transformer block along time followed by one along frequency bands."""

    def __init__(self, config: SeparatorConfig) -> None:
        super().__init__()
        self.time = TransformerBlock(config, conv_kernel=config.conv_kernel)
        self.band = TransformerBlock(
            config, bias_length=config.bands if config.band_bias else 0
        )

    def __call__(
        self,
        x: mx.array,
        time_rotary: tuple[mx.array, mx.array],
        band_rotary: tuple[mx.array, mx.array],
    ) -> mx.array:
        batch, frames, bands, dim = x.shape
        x = self.time(
            x.transpose(0, 2, 1, 3).reshape(batch * bands, frames, dim), time_rotary
        )
        x = x.reshape(batch, bands, frames, dim).transpose(0, 2, 1, 3)
        x = self.band(x.reshape(batch * frames, bands, dim), band_rotary)
        return x.reshape(batch, frames, bands, dim)


class Downsample(nn.Module):
    """Halves the frame rate of band tokens."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, kernel_size=5, stride=2, padding=2, groups=dim)
        self.proj = nn.Linear(dim, dim)
        self.norm = RMSNorm(dim)

    def __call__(self, x: mx.array) -> mx.array:
        batch, frames, bands, dim = x.shape
        h = self.conv(x.transpose(0, 2, 1, 3).reshape(batch * bands, frames, dim))
        h = nn.silu(self.norm(self.proj(h)))
        return h.reshape(batch, bands, h.shape[1], dim).transpose(0, 2, 1, 3)


class Upsample(nn.Module):
    """Doubles the frame rate of band tokens and adds a linear projection of ``skip``."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, dim)

    def __call__(self, x: mx.array, skip: mx.array) -> mx.array:
        following = mx.concatenate((x[:, 1:], x[:, -1:]), axis=1)
        batch, frames, bands, dim = x.shape
        up = mx.stack((x, 0.5 * (x + following)), axis=2).reshape(
            batch, frames * 2, bands, dim
        )
        return up[:, : skip.shape[1]] + self.proj(skip)


class SpectralAttention(nn.Module):
    """Learned queries attending over frequency bins/bands, followed by SwiGLU FFN."""

    def __init__(self, dim: int, heads: int, queries: int, keys: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.queries = mx.zeros((heads, queries, self.head_dim))
        self.bias = mx.zeros((heads, queries, keys))
        self.norm = RMSNorm(dim, eps=1e-6)
        self.key_value = nn.Linear(dim, 2 * dim, bias=False)
        self.out = nn.Linear(dim, dim, bias=False)
        self.feed_forward_norm = RMSNorm(dim, eps=1e-6)
        self.feed_forward_in = nn.Linear(dim, 4 * dim)
        self.feed_forward_out = nn.Linear(2 * dim, dim)

    def __call__(self, x: mx.array) -> mx.array:
        batch, frames, keys, _ = x.shape
        bf = batch * frames
        kv = self.key_value(self.norm(x)).reshape(
            bf, keys, self.heads, 2, self.head_dim
        )
        k = kv[:, :, :, 0].transpose(0, 2, 1, 3)
        v = kv[:, :, :, 1].transpose(0, 2, 1, 3)
        q = mx.broadcast_to(
            self.queries.astype(x.dtype)[None],
            (bf, self.heads, self.queries.shape[1], self.head_dim),
        )
        attended = mx.fast.scaled_dot_product_attention(
            q,
            k,
            v,
            scale=self.head_dim**-0.5,
            mask=self.bias.astype(x.dtype),
        )
        x = self.out(
            attended.transpose(0, 2, 1, 3).reshape(
                batch, frames, self.queries.shape[1], -1
            )
        )
        ff = self.feed_forward_in(self.feed_forward_norm(x))
        half = ff.shape[-1] // 2
        value, gate = ff[..., :half], ff[..., half:]
        return x + self.feed_forward_out(value * nn.silu(gate))


class SpectralEncoder(nn.Module):
    """Compresses frequency bins of each spectrogram frame into band tokens."""

    def __init__(self, config: SeparatorConfig, channels: int) -> None:
        super().__init__()
        dim = config.spectral_dim
        self.conv_in = nn.Conv2d(channels, dim, kernel_size=3, padding=1)
        self.norm_in = RMSNorm(dim, eps=1e-6)
        self.attention = SpectralAttention(
            dim, config.spectral_heads, queries=config.bands, keys=N_FREQS
        )
        self.conv_out = nn.Conv2d(dim, config.dim, kernel_size=3, padding=1)
        self.norm_out = RMSNorm(config.dim, eps=1e-6)

    def __call__(self, spectrum: mx.array) -> mx.array:
        # spectrum arrives NHWC: [batch, frames, freqs, channels].
        x = self.norm_in(self.conv_in(spectrum))
        x = self.attention(x)
        return self.norm_out(self.conv_out(x))


class SpectralDecoder(nn.Module):
    """Expands band tokens back into spectrogram frequency bins."""

    def __init__(self, config: SeparatorConfig, channels: int) -> None:
        super().__init__()
        dim = config.spectral_dim
        self.conv_in = nn.Conv2d(config.dim, dim, kernel_size=3, padding=1)
        self.attention = SpectralAttention(
            dim, config.spectral_heads, queries=N_FREQS, keys=config.bands
        )
        self.conv_out = nn.Conv2d(dim, channels, kernel_size=3, padding=1)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.conv_in(x)
        return self.conv_out(self.attention(x))


class Adapter(nn.Module):
    """Projects encoder layer features to a residual added across all bands of a frame."""

    def __init__(self, config: SeparatorConfig) -> None:
        super().__init__()
        self.layer_weight = mx.zeros((config.feature_layers, config.feature_dim))
        self.layer_bias = mx.zeros((config.feature_dim,))
        self.proj_in = nn.Linear(config.feature_dim, config.dim)
        self.proj_out = nn.Linear(config.dim, config.dim)
        self.conv = nn.Conv1d(
            config.dim, config.dim, kernel_size=3, padding=1, groups=config.dim
        )

    def __call__(self, features: mx.array) -> mx.array:
        dtype = self.proj_in.weight.dtype
        f = features.astype(dtype)
        x = mx.sum(
            f * self.layer_weight.astype(dtype), axis=2
        ) + self.layer_bias.astype(dtype)
        x = self.proj_out(nn.gelu(self.proj_in(x)))
        return self.conv(x)[:, :, None, :]


class Separator(nn.Module):
    """Separates chunks of a stereo mixture conditioned on encoder features."""

    def __init__(self, config: SeparatorConfig) -> None:
        super().__init__()
        self.config = config
        iterative = config.refinement_passes > 0
        self.outputs = config.stems + 1 if iterative else config.stems
        self.inputs = self.outputs if iterative else 1
        channels = 2 * CHANNELS * self.inputs
        self.encoder = SpectralEncoder(config, channels)
        self.decoder = SpectralDecoder(config, channels * self.outputs)
        self.pass_embedding = (
            mx.zeros((config.refinement_passes, config.dim)) if iterative else None
        )
        self.adapters = [Adapter(config) for _ in range(len(config.strides) + 1)]
        self.layers = [AxialLayer(config) for _ in config.strides]
        levels = int(math.log2(max(config.strides)))
        self.downsample = [Downsample(config.dim) for _ in range(levels)]
        self.upsample = [Upsample(config.dim) for _ in range(levels)]

    def __call__(
        self, mixture: mx.array, features: mx.array, passes: int = 1
    ) -> mx.array:
        """Separates ``mixture`` ``[batch, 2, samples]`` into ``[batch, stems, 2, samples]``."""
        strides = (1, *self.config.strides)
        residuals = [
            adapter(features[:, ::stride])
            for adapter, stride in zip(self.adapters, strides)
        ]
        mix = mixture.astype(mx.float32)[:, None, :, :]
        if self.pass_embedding is None:
            return self._estimate(mix, residuals)

        estimates = mx.broadcast_to(
            mix / self.outputs, (mix.shape[0], self.outputs, mix.shape[2], mix.shape[3])
        )
        for step in range(passes):
            emb = self.pass_embedding[min(step, self.pass_embedding.shape[0] - 1)]
            estimates = self._estimate(estimates, residuals, emb)
            residual_fix = (
                mix - mx.sum(estimates, axis=1, keepdims=True)
            ) / self.outputs
            estimates = estimates + residual_fix
            mx.eval(estimates)
        return estimates[:, : self.config.stems]

    def _estimate(
        self,
        sources: mx.array,
        residuals: list[mx.array],
        embedding: mx.array | None = None,
    ) -> mx.array:
        batch, inputs, channels, samples = sources.shape
        window = periodic_hann_window(N_FFT)
        flat_sources = sources.reshape(batch * inputs * channels, samples)
        spectrum = stft_batch(flat_sources, N_FFT, HOP_LENGTH, window, center=True)
        frames = spectrum.shape[1]
        spec = spectrum.reshape(batch, inputs, channels, frames, N_FREQS)

        # Match PyTorch: view_as_real(spec).movedim(-1, 3).flatten(1, 3) -> [B, in*ch*2, T, F]
        # then transpose to NHWC [B, T, F, in*ch*2] for MLX Conv2d.
        x = mx.stack((spec.real, spec.imag), axis=3)  # [B, in, ch, 2, T, F]
        x = x.reshape(batch, inputs * channels * 2, frames, N_FREQS).transpose(
            0, 2, 3, 1
        )

        dtype = residuals[0].dtype
        masks = self._transform(x.astype(dtype), residuals, embedding).astype(
            mx.float32
        )
        # masks: [B, T, F, 2*out*in*ch] -> [B, 2, out, in, ch, T, F]
        masks = masks.transpose(0, 3, 1, 2).reshape(
            batch, 2, self.outputs, inputs, channels, frames, N_FREQS
        )
        m_real, m_imag = masks[:, 0], masks[:, 1]
        s_real, s_imag = spec.real[:, None], spec.imag[:, None]
        out_real = mx.sum(m_real * s_real - m_imag * s_imag, axis=2)
        out_imag = mx.sum(m_real * s_imag + m_imag * s_real, axis=2)
        out_spec = (
            (out_real + 1j * out_imag)
            .reshape(batch * self.outputs * channels, frames, N_FREQS)
            .transpose(0, 2, 1)
        )

        estimates = istft_batch(out_spec, N_FFT, HOP_LENGTH, window, length=samples)
        return estimates.reshape(batch, self.outputs, channels, samples)

    def _transform(
        self,
        spectrum: mx.array,
        residuals: list[mx.array],
        embedding: mx.array | None,
    ) -> mx.array:
        x = self.encoder(spectrum)
        if embedding is not None:
            x = x + embedding.astype(x.dtype)
        x = _add_residual(x, residuals[0])
        band_rotary = _rotary(self.config.bands)
        skips: list[mx.array] = []
        stride = 1
        for layer, next_stride, residual in zip(
            self.layers, self.config.strides, residuals[1:]
        ):
            if next_stride > stride:
                skips.append(x)
                x = self.downsample[len(skips) - 1](x)
            elif next_stride < stride:
                skip = skips.pop()
                x = self.upsample[len(skips)](x, skip)
            stride = next_stride
            x = layer(x, _rotary(x.shape[1]), band_rotary)
            x = _add_residual(x, residual)
        return self.decoder(x)


def _add_residual(x: mx.array, residual: mx.array) -> mx.array:
    pad_t = x.shape[1] - residual.shape[1]
    if pad_t > 0:
        residual = mx.pad(residual, ((0, 0), (0, pad_t), (0, 0), (0, 0)))
    return x + residual.astype(x.dtype)


def _rotary(length: int) -> tuple[mx.array, mx.array]:
    frequencies = 10000.0 ** (-mx.arange(0, HEAD_DIM, 2, dtype=mx.float32) / HEAD_DIM)
    angles = mx.arange(length, dtype=mx.float32)[:, None] * frequencies[None, :]
    return rotary_embedding(angles)
