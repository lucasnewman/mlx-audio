# Copyright (c) 2026 Prince Canuma and contributors (https://github.com/Blaizzy/mlx-audio)
# Adapted from Meta FAIR Stem Fission (MIT License): https://github.com/facebookresearch/stem-fission

"""Rotary position embeddings shared by the encoder and separator."""

import mlx.core as mx


def rotary_embedding(angles: mx.array) -> tuple[mx.array, mx.array]:
    """Returns ``(cos, sin)`` in float32 for rotation angles ``[length, head_dim // 2]``."""
    angles_f = angles.astype(mx.float32)
    return mx.cos(angles_f), mx.sin(angles_f)


def apply_rotary(x: mx.array, rotary: tuple[mx.array, mx.array]) -> mx.array:
    """Rotates adjacent channel pairs of ``x`` ``[..., length, head_dim]``."""
    cos, sin = rotary
    x_f = x.astype(mx.float32)
    even = x_f[..., 0::2]
    odd = x_f[..., 1::2]
    out_even = even * cos - odd * sin
    out_odd = even * sin + odd * cos
    return mx.stack((out_even, out_odd), axis=-1).reshape(x.shape).astype(x.dtype)
