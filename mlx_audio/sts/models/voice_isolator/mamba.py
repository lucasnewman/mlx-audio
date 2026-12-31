# SPDX-FileCopyrightText: Copyright 2026 Inworld AI
# SPDX-License-Identifier: Apache-2.0
# Adapted for MLX from inworld-ai/voice-isolator.
"""Mamba-1 with a native selective scan that can carry its state."""

import math

import mlx.core as mx
import mlx.nn as nn

METAL_STATES = 16
_SCAN_SOURCE = """
    uint index = thread_position_in_grid.x;
    uint batch = u_shape[0];
    uint frames = u_shape[1];
    uint channels = u_shape[2];
    uint states = a_shape[1];
    if (index >= batch * channels) return;
    uint row = index / channels;
    uint channel = index % channels;
    float h[16];
    float rate[16];
    for (uint n = 0; n < states; ++n) {
        rate[n] = a[channel * states + n];
        h[n] = CARRIED;
    }
    float skip = d[channel];
    for (uint t = 0; t < frames; ++t) {
        uint at = (row * frames + t) * channels + channel;
        uint bt = (row * frames + t) * states;
        float step = delta[at];
        float x = u[at];
        float drive = step * x;
        float value = 0.0f;
        for (uint n = 0; n < states; ++n) {
            h[n] = precise::exp(step * rate[n]) * h[n] + drive * b[bt + n];
            value += h[n] * c[bt + n];
        }
        y[at] = value + x * skip;
    }
    for (uint n = 0; n < states; ++n) {
        last[index * states + n] = h[n];
    }
"""
_kernels = {}


def _scan_kernel(carrying):
    """The scan compiled for Apple's GPU, or None where Metal is unavailable."""
    if carrying not in _kernels:
        _kernels[carrying] = None
        if mx.metal.is_available():
            _kernels[carrying] = mx.fast.metal_kernel(
                name=f"voice_isolator_scan_{int(carrying)}",
                input_names=["u", "delta", "a", "b", "c", "d"]
                + (["carried"] if carrying else []),
                output_names=["y", "last"],
                source=_SCAN_SOURCE.replace(
                    "CARRIED", "carried[index * states + n]" if carrying else "0.0f"
                ),
            )
    return _kernels[carrying]


def selective_scan(u, delta, a, b, c, d, state=None):
    """Scan ``u`` [batch, frames, channels] in float32.

    ``delta`` are the positive step sizes, ``a`` [channels, states] the
    negative decay rates, ``b`` and ``c`` [batch, frames, states] the input
    and output projections and ``d`` [channels] the skip gains. ``state``
    [batch, channels, states] is the state carried in, zeros when None.
    Returns the output and the state after the last frame.
    """
    u, delta, a, b, c, d = (v.astype(mx.float32) for v in (u, delta, a, b, c, d))
    batch, frames, channels = u.shape
    states = a.shape[-1]
    if state is not None:
        state = state.astype(mx.float32)
    kernel = (
        _scan_kernel(state is not None)
        if mx.default_device() == mx.gpu and states <= METAL_STATES
        else None
    )
    if kernel is not None and batch * frames * channels:
        threads = batch * channels
        return tuple(
            kernel(
                inputs=[u, delta, a, b, c, d] + ([] if state is None else [state]),
                grid=(threads, 1, 1),
                threadgroup=(min(256, threads), 1, 1),
                output_shapes=[u.shape, (batch, channels, states)],
                output_dtypes=[mx.float32, mx.float32],
            )
        )
    h = mx.zeros((batch, channels, states)) if state is None else state
    output = []
    for t in range(frames):
        step = delta[:, t, :, None]
        h = mx.exp(step * a) * h + step * b[:, t, None, :] * u[:, t, :, None]
        output.append(mx.sum(h * c[:, t, None, :], axis=-1))
        if t % 64 == 63:
            # Bound the lazy graph on long sequences.
            mx.eval(h, output[-1])
    y = mx.stack(output, axis=1) + u * d if output else mx.zeros_like(u)
    return y, h


class DepthwiseConv1d(nn.Module):
    """Causal depthwise convolution holding the checkpoint's [C, 1, K] weight."""

    def __init__(self, channels, kernel_size):
        super().__init__()
        self.weight = mx.zeros((channels, 1, kernel_size))
        self.bias = mx.zeros((channels,))

    def __call__(self, history, frames):
        """Convolve [batch, kernel - 1 + frames, channels] to ``frames`` outputs."""
        return self.bias + sum(
            history[:, k : k + frames] * self.weight[:, 0, k]
            for k in range(self.weight.shape[-1])
        )


class Mamba(nn.Module):
    """One selective state-space layer.

    The carried state is the last ``kernel - 1`` convolution inputs
    [batch, kernel - 1, inner] and the scan state [batch, inner, states].
    """

    def __init__(self, config):
        super().__init__()
        dim = config.width
        inner = dim * config.mamba_expand
        self.d_state = config.mamba_state
        self.d_conv = config.mamba_conv
        self.dt_rank = math.ceil(dim / 16)
        self.in_proj = nn.Linear(dim, 2 * inner, bias=False)
        self.conv1d = DepthwiseConv1d(inner, config.mamba_conv)
        self.x_proj = nn.Linear(inner, self.dt_rank + 2 * self.d_state, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, inner)
        self.A_log = mx.broadcast_to(
            mx.log(mx.arange(1, self.d_state + 1, dtype=mx.float32)),
            (inner, self.d_state),
        )
        self.D = mx.ones((inner,))
        self.out_proj = nn.Linear(inner, dim, bias=False)

    def __call__(self, x, state=None):
        batch, frames, _ = x.shape
        u, z = mx.split(self.in_proj(x), 2, axis=-1)
        tail = (
            mx.zeros((batch, self.d_conv - 1, u.shape[-1]))
            if state is None
            else state[0]
        )
        history = mx.concatenate([tail, u], axis=1)
        tail = history[:, history.shape[1] - (self.d_conv - 1) :]
        u = nn.silu(self.conv1d(history, frames))
        dt, b, c = mx.split(
            self.x_proj(u), [self.dt_rank, self.dt_rank + self.d_state], axis=-1
        )
        delta = nn.softplus(self.dt_proj(dt))
        y, scan_state = selective_scan(
            u,
            delta,
            -mx.exp(self.A_log),
            b,
            c,
            self.D,
            None if state is None else state[1],
        )
        return self.out_proj(y * nn.silu(z)), (tail, scan_state)


class BidirectionalMamba(nn.Module):
    """Forward and backward scans projected together; forward only if causal."""

    def __init__(self, config, causal):
        super().__init__()
        dim = config.width
        self.causal = causal
        self.forward_blocks = Mamba(config)
        if not causal:
            self.backward_blocks = Mamba(config)
        self.output_proj = nn.Linear(dim if causal else 2 * dim, dim)
        self.norm = nn.LayerNorm(dim)

    def merge(self, forward, x):
        """Project a forward-only scan, as a causal position does."""
        forward = forward + x
        if not self.causal:
            forward = mx.concatenate([forward, mx.zeros_like(x)], axis=-1)
        return self.norm(self.output_proj(forward))

    def __call__(self, x, causal=False):
        forward, _ = self.forward_blocks(x)
        if self.causal or causal:
            return self.merge(forward, x)
        backward, _ = self.backward_blocks(x[:, ::-1])
        return self.norm(
            self.output_proj(
                mx.concatenate([forward + x, backward[:, ::-1] + x], axis=-1)
            )
        )


class DualPathMamba(nn.Module):
    """Mamba along time within each band, then across bands."""

    def __init__(self, config):
        super().__init__()
        self.time_mamba = BidirectionalMamba(config, causal=config.causal)
        self.freq_mamba = BidirectionalMamba(config, causal=False)

    def across_bands(self, time, shape):
        batch, bands, frames, width = shape
        x = time.reshape(batch, bands, frames, width).transpose(0, 2, 1, 3)
        x = x.reshape(batch * frames, bands, width)
        x = x + self.freq_mamba(x)
        return x.reshape(batch, frames, bands, width).transpose(0, 2, 1, 3)

    def __call__(self, x, causal):
        batch, bands, frames, width = x.shape
        time = x.reshape(batch * bands, frames, width)
        time = time + self.time_mamba(time, causal)
        return self.across_bands(time, x.shape)
