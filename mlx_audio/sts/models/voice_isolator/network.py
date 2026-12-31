# SPDX-FileCopyrightText: Copyright 2026 Inworld AI
# SPDX-License-Identifier: Apache-2.0
# Adapted for MLX from inworld-ai/voice-isolator.
"""Dual-path attention blocks and the per-band decoder."""

import mlx.core as mx
import mlx.nn as nn


def rope_tables(frames, head_dim):
    """Cosine and sine tables [frames, head_dim / 2] of rotary positions."""
    half = head_dim // 2
    inverse = mx.power(10000.0, -mx.arange(half, dtype=mx.float32) / half)
    angles = mx.arange(frames, dtype=mx.float32)[:, None] * inverse[None]
    return mx.cos(angles), mx.sin(angles)


def apply_rope(x, cos, sin):
    """Rotate ``x`` [batch, heads, frames, head_dim] by the tables."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return mx.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def exclusive(output, value):
    """Remove each token's component along its own value."""
    scale = mx.sum(output * value, axis=-1, keepdims=True) / mx.maximum(
        mx.sum(value * value, axis=-1, keepdims=True), 1e-6
    )
    return output - scale * value


def attention(query, key, value, mask=None):
    return mx.fast.scaled_dot_product_attention(
        query, key, value, scale=query.shape[-1] ** -0.5, mask=mask
    )


def split_heads(qkv, heads):
    """Split [batch, tokens, 3 * width] into three [batch, heads, tokens, dim]."""
    batch, tokens, width = qkv.shape
    qkv = qkv.reshape(batch, tokens, 3, heads, width // (3 * heads))
    qkv = qkv.transpose(2, 0, 3, 1, 4)
    return qkv[0], qkv[1], qkv[2]


def merge_heads(x):
    batch, heads, tokens, dim = x.shape
    return x.transpose(0, 2, 1, 3).reshape(batch, tokens, heads * dim)


def window_mask(frames, window):
    """Causal mask that also drops keys ``window`` or more frames behind."""
    positions = mx.arange(frames)
    lag = positions[:, None] - positions[None, :]
    return (lag >= 0) & (lag < window)


class TimeAttention(nn.Module):
    """Self attention along time with rotary positions."""

    def __init__(self, config, exclusive_attention):
        super().__init__()
        self.num_heads = config.num_heads
        self.head_dim = config.width // config.num_heads
        self.exclusive = exclusive_attention
        self.window = config.attention_window_frames
        self.qkv = nn.Linear(config.width, 3 * config.width)
        self.proj = nn.Linear(config.width, config.width)

    def __call__(self, x, causal):
        frames = x.shape[1]
        query, key, value = split_heads(self.qkv(x), self.num_heads)
        cos, sin = rope_tables(frames, self.head_dim)
        mask = None
        if causal:
            mask = (
                window_mask(frames, self.window)
                if 0 < self.window < frames
                else "causal"
            )
        output = attention(
            apply_rope(query, cos, sin), apply_rope(key, cos, sin), value, mask
        )
        if self.exclusive:
            output = exclusive(output, value)
        return self.proj(merge_heads(output))


class TimeBlock(nn.Module):
    """A pre-norm transformer layer along time."""

    def __init__(self, config, exclusive_attention):
        super().__init__()
        dim = config.width
        self.norm1 = nn.LayerNorm(dim)
        self.attn = TimeAttention(config, exclusive_attention)
        self.norm2 = nn.LayerNorm(dim)
        # Indices follow the checkpoint's Sequential.
        self.ffn = [
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Identity(),
            nn.Linear(4 * dim, dim),
        ]

    def feed_forward(self, x):
        y = self.norm2(x)
        for layer in self.ffn:
            y = layer(y)
        return x + y

    def __call__(self, x, causal):
        return self.feed_forward(x + self.attn(self.norm1(x), causal))


class BandAttention(nn.Module):
    """Holds the packed projection of the checkpoint's multi-head attention."""

    def __init__(self, dim):
        super().__init__()
        self.in_proj_weight = mx.zeros((3 * dim, dim))
        self.in_proj_bias = mx.zeros((3 * dim,))
        self.out_proj = nn.Linear(dim, dim)


class BandTransformer(nn.Module):
    """A pre-norm transformer layer across the bands of one frame."""

    def __init__(self, config, exclusive_attention):
        super().__init__()
        dim = config.width
        self.num_heads = config.num_heads
        self.exclusive = exclusive_attention
        self.self_attn = BandAttention(dim)
        self.linear1 = nn.Linear(dim, 4 * dim)
        self.linear2 = nn.Linear(4 * dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def __call__(self, x):
        attn = self.self_attn
        qkv = self.norm1(x) @ attn.in_proj_weight.T + attn.in_proj_bias
        query, key, value = split_heads(qkv, self.num_heads)
        output = attention(query, key, value)
        if self.exclusive:
            output = exclusive(output, value)
        x = x + attn.out_proj(merge_heads(output))
        return x + self.linear2(nn.gelu(self.linear1(self.norm2(x))))


class DualPathAttention(nn.Module):
    """Attention along time within each band, then across bands."""

    def __init__(self, config):
        super().__init__()
        enabled = config.exclusive_self_attention
        self.time_transformer = TimeBlock(
            config, enabled and config.exclusive_axes in ("both", "time")
        )
        self.band_transformer = BandTransformer(
            config, enabled and config.exclusive_axes in ("both", "band")
        )

    def across_bands(self, rows, shape):
        batch, bands, frames, width = shape
        x = rows.reshape(batch, bands, frames, width).transpose(0, 2, 1, 3)
        x = self.band_transformer(x.reshape(batch * frames, bands, width))
        return x.reshape(batch, frames, bands, width).transpose(0, 2, 1, 3)

    def __call__(self, x, causal):
        batch, bands, frames, width = x.shape
        rows = self.time_transformer(x.reshape(batch * bands, frames, width), causal)
        return self.across_bands(rows, x.shape)


class Decoder(nn.Module):
    """Per-band heads: a complex mask and a residual for every bin."""

    def __init__(self, config):
        super().__init__()
        dim = config.width
        self._edges = config.band_edges
        self.condition = nn.Linear(2, 2 * dim)
        self.heads = [
            [
                nn.LayerNorm(dim),
                nn.Linear(dim, dim),
                nn.GELU(),
                nn.Linear(dim, 4 * (end - start)),
            ]
            for start, end in self._edges
        ]

    def __call__(self, features):
        """Map [batch, bands, frames, width] to [batch, bins, frames, 4]."""
        batch, _, frames, _ = features.shape
        scale, shift = mx.split(self.condition(mx.array([1.0, 0.0])), 2, axis=-1)
        features = features * (1 + scale) + shift
        bands = []
        for index, ((start, end), head) in enumerate(zip(self._edges, self.heads)):
            x = features[:, index]
            for layer in head:
                x = layer(x)
            bands.append(x.reshape(batch, frames, end - start, 4))
        return mx.concatenate(bands, axis=2).transpose(0, 2, 1, 3)
