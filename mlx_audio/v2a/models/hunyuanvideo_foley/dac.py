"""The DAC VAE decoder (latents at 50 Hz -> 48 kHz audio) in MLX.

Port of ``hunyuanvideo_foley/models/dac_vae`` (decode path only). Weight norm is
folded into plain kernels in the converted checkpoint.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn


class Snake(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.alpha = mx.ones((c,))

    def __call__(self, x):  # [B, L, C]
        return x + mx.reciprocal(self.alpha + 1e-9) * mx.square(mx.sin(self.alpha * x))


class Conv(nn.Module):
    def __init__(self, cin, cout, k, dilation=1, padding=0):
        super().__init__()
        self.weight = mx.zeros((cout, k, cin))
        self.bias = mx.zeros((cout,))
        self.dilation, self.padding = dilation, padding

    def __call__(self, x):
        return (
            mx.conv1d(x, self.weight, padding=self.padding, dilation=self.dilation)
            + self.bias
        )


class ConvT(nn.Module):
    def __init__(self, cin, cout, k, stride, padding, output_padding):
        super().__init__()
        self.weight = mx.zeros((cout, k, cin))
        self.bias = mx.zeros((cout,))
        self.stride, self.padding, self.output_padding = stride, padding, output_padding

    def __call__(self, x):
        return (
            mx.conv_transpose1d(
                x,
                self.weight,
                stride=self.stride,
                padding=self.padding,
                output_padding=self.output_padding,
            )
            + self.bias
        )


class ResidualUnit(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        self.block = [
            Snake(dim),
            Conv(dim, dim, 7, dilation, ((7 - 1) * dilation) // 2),
            Snake(dim),
            Conv(dim, dim, 1),
        ]

    def __call__(self, x):
        y = x
        for layer in self.block:
            y = layer(y)
        pad = (x.shape[1] - y.shape[1]) // 2
        if pad > 0:
            x = x[:, pad:-pad]
        return x + y


class DecoderBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.block = [
            Snake(cin),
            ConvT(cin, cout, 2 * stride, stride, math.ceil(stride / 2), stride % 2),
            ResidualUnit(cout, 1),
            ResidualUnit(cout, 3),
            ResidualUnit(cout, 9),
        ]

    def __call__(self, x):
        for layer in self.block:
            x = layer(x)
        return x


class Decoder(nn.Module):
    def __init__(self, latent_dim=128, channels=2048, rates=(8, 5, 4, 3, 2)):
        super().__init__()
        layers = [Conv(latent_dim, channels, 7, padding=3)]
        for i, s in enumerate(rates):
            layers.append(DecoderBlock(channels // 2**i, channels // 2 ** (i + 1), s))
        out = channels // 2 ** len(rates)
        layers += [Snake(out), Conv(out, 1, 7, padding=3)]
        self.model = layers

    def __call__(self, x):
        for layer in self.model:
            x = layer(x)
        return mx.tanh(x)


class DACDecoder(nn.Module):
    sample_rate = 48000

    def __init__(self, latent_dim=128, decoder_dim=2048, decoder_rates=(8, 5, 4, 3, 2)):
        super().__init__()
        self.post_quant_conv = Conv(latent_dim, latent_dim, 1)
        self.decoder = Decoder(latent_dim, decoder_dim, tuple(decoder_rates))
        self.hop_length = math.prod(decoder_rates)  # samples per latent frame (960)

    def __call__(self, z):
        """z: [B, 128, T] latents -> audio [B, 1, T * 960] (float32)."""
        x = self.post_quant_conv(z.transpose(0, 2, 1).astype(mx.float32))
        return self.decoder(x).transpose(0, 2, 1)

    def decode(self, z: mx.array, chunk: int = 50, context: int = 16) -> mx.array:
        """Decode in overlapping chunks of ``chunk`` latent frames (1 s) with
        ``context`` frames on each side, so memory stays flat for long clips (2 GB
        instead of 5.6 GB for 15 s).
        The decoder is convolutional with a short receptive field, so the
        cropped chunks join into the same audio as one full pass."""
        frames = z.shape[-1]
        if frames <= chunk + 2 * context:
            return self(z)
        hop = self.hop_length
        pieces = []
        for start in range(0, frames, chunk):
            a, b = max(0, start - context), min(frames, start + chunk + context)
            y = self(z[..., a:b])
            keep = min(chunk, frames - start)
            y = y[..., (start - a) * hop : (start - a + keep) * hop]
            mx.eval(y)
            pieces.append(y)
        return mx.concatenate(pieces, axis=-1)
