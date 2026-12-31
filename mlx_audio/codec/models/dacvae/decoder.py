"""DAC waveform decoder for checkpoints with weight normalization folded into kernels."""

import math
from collections.abc import Sequence

import mlx.core as mx
import mlx.nn as nn


class Snake1d(nn.Module):
    def __init__(self, channels: int, eps: float = 0.0):
        super().__init__()
        self.alpha = mx.ones((channels,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        # Keep TADA's power operation for parity with its published codec.
        if self.eps == 0.0:
            return x + (1.0 / self.alpha) * mx.power(mx.sin(self.alpha * x), 2)
        return x + mx.reciprocal(self.alpha + self.eps) * mx.square(
            mx.sin(self.alpha * x)
        )


class ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int = 1, snake_eps: float = 0.0):
        super().__init__()
        self.block = [
            Snake1d(dim, snake_eps),
            nn.Conv1d(dim, dim, kernel_size=7, dilation=dilation, padding=3 * dilation),
            Snake1d(dim, snake_eps),
            nn.Conv1d(dim, dim, kernel_size=1),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        y = x
        for layer in self.block:
            y = layer(y)
        return x + y


class DecoderBlock(nn.Module):
    def __init__(
        self, dim: int, stride: int, snake_eps: float = 0.0, exact_length: bool = True
    ):
        super().__init__()
        self.block = [
            Snake1d(dim, snake_eps),
            nn.ConvTranspose1d(
                dim,
                dim // 2,
                kernel_size=2 * stride,
                stride=stride,
                padding=(stride + 1) // 2,
                output_padding=stride % 2 if exact_length else 0,
            ),
            ResidualUnit(dim // 2, dilation=1, snake_eps=snake_eps),
            ResidualUnit(dim // 2, dilation=3, snake_eps=snake_eps),
            ResidualUnit(dim // 2, dilation=9, snake_eps=snake_eps),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.block:
            x = layer(x)
        return x


class PlainDACDecoder(nn.Module):
    """Decode channels-last latents using one upsampling block per configured rate."""

    def __init__(
        self,
        latent_dim: int,
        channels: int,
        rates: Sequence[int],
        *,
        snake_eps: float = 1e-9,
        exact_length: bool = True,
    ):
        super().__init__()
        if any(stride < 1 for stride in rates) or channels < 2 ** len(rates):
            raise ValueError(
                "Each DAC decoder stage needs a positive stride and output width"
            )

        # Propagate the output convolution's radius back to latent frames.
        # Each block has three dilated 7-tap kernels and a 2*stride upsampler.
        radius = 3
        for stride in reversed(rates):
            radius = math.ceil((radius + 3 * (1 + 3 + 9)) / stride) + 1
        self.context_frames = radius + 3  # input convolution

        self.model = [nn.Conv1d(latent_dim, channels, kernel_size=7, padding=3)]
        for stride in rates:
            self.model.append(DecoderBlock(channels, stride, snake_eps, exact_length))
            channels //= 2
        self.model.extend(
            [
                Snake1d(channels, snake_eps),
                nn.Conv1d(channels, 1, kernel_size=7, padding=3),
            ]
        )

    def decode(self, x: mx.array) -> mx.array:
        for layer in self.model:
            x = layer(x)
        return mx.tanh(x)

    __call__ = decode
