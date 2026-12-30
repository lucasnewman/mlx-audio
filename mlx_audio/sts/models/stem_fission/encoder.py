# Copyright (c) 2026 Prince Canuma and contributors (https://github.com/Blaizzy/mlx-audio)
# Adapted from Meta FAIR Stem Fission (MIT License): https://github.com/facebookresearch/stem-fission

"""PupuM2D-derived audio encoder for Meta FAIR Stem Fission."""

import math

import mlx.core as mx
import mlx.nn as nn

from .audio import log_mel_spectrogram, resample_waveform
from .config import (
    ENCODER_FEATURE_DIM,
    ENCODER_PATCH_SIZE,
    ENCODER_PATCHES_PER_STEP,
    ENCODER_POOLED_DIM,
    ENCODER_SAMPLE_RATE,
    ENCODER_STEP_LENGTH,
    HOP_LENGTH,
    SAMPLE_RATE,
    EncoderConfig,
)
from .rotary import apply_rotary, rotary_embedding


class EncoderBlock(nn.Module):
    """Pre-norm self-attention with 2D RoPE followed by a SwiGLU feed-forward layer."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.attention_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.attention_out = nn.Linear(dim, dim)
        self.feed_forward_norm = nn.LayerNorm(dim)
        self.feed_forward_in = nn.Linear(dim, 8 * dim)
        self.feed_forward_out = nn.Linear(4 * dim, dim)

    def __call__(self, x: mx.array, rotary: tuple[mx.array, mx.array]) -> mx.array:
        b, seq, _ = x.shape
        qkv = self.qkv(self.attention_norm(x)).reshape(
            b, seq, 3, self.heads, self.head_dim
        )
        q = qkv[:, :, 0].transpose(0, 2, 1, 3)
        k = qkv[:, :, 1].transpose(0, 2, 1, 3)
        v = qkv[:, :, 2].transpose(0, 2, 1, 3)
        attended = mx.fast.scaled_dot_product_attention(
            apply_rotary(q, rotary),
            apply_rotary(k, rotary),
            v,
            scale=self.head_dim**-0.5,
        )
        x = x + self.attention_out(attended.transpose(0, 2, 1, 3).reshape(b, seq, -1))

        ff_in = self.feed_forward_in(self.feed_forward_norm(x))
        half = ff_in.shape[-1] // 2
        gate, value = ff_in[..., :half], ff_in[..., half:]
        return x + self.feed_forward_out(nn.silu(gate) * value)


class AudioEncoder(nn.Module):
    """Encodes stereo audio into multi-layer conditioning features at the separator frame rate."""

    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.patch_embedding = nn.Conv2d(
            1, config.dim, kernel_size=ENCODER_PATCH_SIZE, stride=ENCODER_PATCH_SIZE
        )
        self.patch_norm = nn.LayerNorm(config.dim)
        self.blocks = [
            EncoderBlock(config.dim, config.heads) for _ in range(config.depth)
        ]
        self.norm = nn.LayerNorm(config.dim)

    def __call__(self, audio: mx.array) -> mx.array:
        """Encodes ``audio`` ``[batch, channels, samples]`` at 44.1 kHz.

        Returns features ``[batch, frames, layers, 1024]`` normalized over the last axis.
        """
        frames = math.ceil(audio.shape[-1] / HOP_LENGTH)
        mono = resample_waveform(self._downmix(audio), SAMPLE_RATE, ENCODER_SAMPLE_RATE)
        pad_right = max(0, ENCODER_STEP_LENGTH - mono.shape[-1])
        if pad_right > 0:
            mono = mx.pad(mono, ((0, 0), (0, pad_right)))
        mel = log_mel_spectrogram(mono).astype(self.norm.weight.dtype)
        features = self._encode(mel)
        interpolated = self._interpolate(features, frames).astype(mx.float32)
        mean = mx.mean(interpolated, axis=-1, keepdims=True)
        var = mx.mean(mx.square(interpolated - mean), axis=-1, keepdims=True)
        return (interpolated - mean) * mx.rsqrt(var + 1e-5)

    def _downmix(self, audio: mx.array) -> mx.array:
        if self.config.loudest_channel:
            energy = mx.sum(mx.square(audio.astype(mx.float32)), axis=-1)
            loudest = mx.argmax(energy, axis=1)
            indices = mx.arange(audio.shape[0])
            return audio[indices, loudest]
        return mx.mean(audio, axis=1)

    def _encode(self, mel: mx.array) -> mx.array:
        """Maps ``mel`` ``[batch, frames, 128]`` to ``[batch, steps, layers, 1024]``."""
        # MLX Conv2d expects NHWC: [batch, frames, n_mels, 1].
        x = self.patch_embedding(mel[..., None])  # [batch, steps, patches, dim]
        batch, steps, patches, dim = x.shape
        rotary = self._rotary(steps)
        x = self.patch_norm(x.reshape(batch, steps * patches, dim))
        features = [self._pool(x)]
        for block in self.blocks[:-1]:
            x = block(x, rotary)
            features.append(self._pool(x))
        x = self.norm(self.blocks[-1](x, rotary))
        features.append(self._pool(x))
        return mx.stack(features, axis=2)

    def _rotary(self, steps: int) -> tuple[mx.array, mx.array]:
        """2D RoPE on the ``(step, patch)`` grid with frequencies from 1 to 112 turns."""
        head_dim = self.config.dim // self.config.heads
        exponents = mx.linspace(0.0, math.log2(112.0), head_dim // 4, dtype=mx.float32)
        frequencies = math.pi * (2.0**exponents)
        step = (
            mx.linspace(-1.0, 1.0, steps, dtype=mx.float32)[:, None, None] * frequencies
        )
        patch = (
            mx.linspace(-1.0, 1.0, ENCODER_PATCHES_PER_STEP, dtype=mx.float32)[
                None, :, None
            ]
            * frequencies
        )
        step_b = mx.broadcast_to(
            step, (steps, ENCODER_PATCHES_PER_STEP, frequencies.shape[0])
        )
        patch_b = mx.broadcast_to(
            patch, (steps, ENCODER_PATCHES_PER_STEP, frequencies.shape[0])
        )
        angles = mx.concatenate((step_b, patch_b), axis=-1).reshape(
            steps * ENCODER_PATCHES_PER_STEP, -1
        )
        return rotary_embedding(angles)

    def _pool(self, x: mx.array) -> mx.array:
        """Pools each patch down to ``POOLED_DIM`` channels and joins patches per step."""
        b, seq, dim = x.shape
        pooled = x.reshape(b, seq, ENCODER_POOLED_DIM, dim // ENCODER_POOLED_DIM).mean(
            axis=-1
        )
        return pooled.reshape(b, seq // ENCODER_PATCHES_PER_STEP, ENCODER_FEATURE_DIM)

    def _interpolate(self, features: mx.array, frames: int) -> mx.array:
        """Linearly interpolates ``features`` from encoder steps to separator frames."""
        last_step = features.shape[1] - 1
        seconds = mx.arange(frames, dtype=mx.float32) * (HOP_LENGTH / SAMPLE_RATE)
        position = (
            seconds * ENCODER_SAMPLE_RATE - (ENCODER_STEP_LENGTH - 1) / 2.0
        ) / ENCODER_STEP_LENGTH
        position = mx.clip(position, 0.0, float(last_step))
        left = position.astype(mx.int32)
        right = mx.minimum(left + 1, last_step)
        weight = (position - left.astype(mx.float32)).astype(features.dtype)[
            :, None, None
        ]
        left_f = mx.take(features, left, axis=1)
        right_f = mx.take(features, right, axis=1)
        return left_f + weight * (right_f - left_f)
