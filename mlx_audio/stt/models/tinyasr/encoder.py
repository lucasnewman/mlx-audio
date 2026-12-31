"""TinyASR acoustic frontend and Zipformer2 encoder."""

import math

import mlx.core as mx
import mlx.nn as nn

from mlx_audio.dsp import compute_fbank_kaldi

from .pack import ModelConfig, StackConfig


def features(waveform):
    return compute_fbank_kaldi(
        waveform,
        sample_rate=16000,
        win_len=400,
        win_inc=160,
        num_mels=80,
        win_type="povey",
        high_freq=7600,
        dither=0.0,
        snip_edges=False,
    )


def swoosh_l(x):
    return nn.softplus(x - 4.0) - 0.08 * x - 0.035


def swoosh_r(x):
    return nn.softplus(x - 1.0) - 0.08 * x - 0.3132617


def swash(x):
    return swoosh_r(4 * x) * 0.25


class BiasNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.bias = mx.zeros((dim,))
        self.log_scale = mx.array(0.0)

    def __call__(self, x):
        return (
            x
            * mx.exp(self.log_scale)
            * mx.rsqrt(mx.mean(mx.square(x - self.bias), axis=-1, keepdims=True))
        )


class ConvNeXt(nn.Module):
    def __init__(self, zap):
        super().__init__()
        self.depthwise_conv = nn.Conv2d(128, 128, 7, padding=3, groups=128)
        self.pointwise_conv1 = nn.Conv2d(128, 384, 1)
        self.pointwise_conv2 = nn.Conv2d(384, 128, 1)
        self.activation = swash if zap else swoosh_l

    def __call__(self, x):
        y = self.pointwise_conv1(self.depthwise_conv(x))
        return x + self.pointwise_conv2(self.activation(y))


class Subsampling(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        dim = config.stacks[0].dim
        a, b = (16, 64) if config.zapformer else (8, 32)
        self.conv = [
            nn.Conv2d(1, a, 3, padding=(0, 1)),
            nn.Conv2d(a, b, 3, stride=2),
            nn.Conv2d(b, 128, 3, stride=(1, 2)),
        ]
        self.activation = swash if config.zapformer else swoosh_r
        self.convnext = ConvNeXt(config.zapformer)
        self.out = nn.Linear(128 * 19, dim)
        self.out_norm = None if config.zapformer else BiasNorm(dim)

    def __call__(self, features, cache=None):
        x = features[None, :, :, None]
        for conv in self.conv:
            x = self.activation(conv(x))
        if cache is None:
            x = self.convnext(x)
        else:
            # The live window includes three future rows. Supply three past
            # rows from the previous window for the seven-tap ConvNeXt kernel.
            past = cache.get("embed")
            if past is None:
                past = mx.zeros_like(x[:, :3])
            cache["embed"] = x[:, -6:-3]
            x = self.convnext(mx.concatenate([past, x], axis=1))[:, 3:-3]
        # The projection was trained with channels before frequency.
        x = x[0].swapaxes(1, 2).flatten(1)
        x = self.out(x)
        return self.out_norm(x) if self.out_norm is not None else x * 0.15


def pad_time(x, factor):
    extra = -x.shape[0] % factor
    if not extra:
        return x
    return mx.concatenate([x, mx.repeat(x[-1:], extra, axis=0)])


def relative_positions(length, dim, left=0):
    t = mx.arange(1 - length - left, length, dtype=mx.float32)
    scale = math.sqrt(dim)
    compressed = scale * mx.sign(t) * mx.log1p(mx.abs(t) / scale)
    angle = mx.arctan(compressed * (2 * math.pi / dim))
    phase = angle[:, None] * mx.arange(1, dim // 2 + 1)
    pos = mx.stack([mx.cos(phase), mx.sin(phase)], axis=-1).flatten(1)
    pos[:, -1] = 1.0
    return pos


def split_heads(x, heads):
    return x.reshape(x.shape[0], heads, -1).swapaxes(0, 1)


def _history(x, cache, key, limit):
    if cache is not None:
        if key in cache:
            x = mx.concatenate([cache[key], x])
        cache[key] = x[-limit:]
    return x


def attention_scores(qkp, positions, cfg: StackConfig, scale=1.0, cache=None, left=0):
    t = qkp.shape[0]
    width = cfg.heads * cfg.query
    q, k, p = mx.split(qkp, [width, width * 2], axis=-1)
    k = _history(k, cache, "key", left)
    keys = k.shape[0]
    q, k, p = (split_heads(x, cfg.heads) for x in (q, k, p))
    rel = p @ split_heads(positions, cfg.heads).swapaxes(1, 2)
    # Query i, key j selects lag j-left-i from [1-keys, t-1].
    stride = t + keys - 1
    rel = mx.as_strided(
        rel, (cfg.heads, t, keys), (t * stride, stride - 1, 1), offset=t - 1
    )
    return (q * scale) @ k.swapaxes(1, 2) + rel


class FeedForward(nn.Module):
    def __init__(self, dim, hidden, activation=swoosh_l):
        super().__init__()
        self.in_proj = nn.Linear(dim, hidden)
        self.out_proj = nn.Linear(hidden, dim)
        self.activation = activation

    def __call__(self, x):
        return self.out_proj(self.activation(self.in_proj(x)))


class AttentionWeights(nn.Module):
    def __init__(self, cfg, pos_dim):
        super().__init__()
        self.cfg = cfg
        self.in_proj = nn.Linear(cfg.dim, cfg.heads * (2 * cfg.query + cfg.pos))
        self.linear_pos = nn.Linear(pos_dim, cfg.heads * cfg.pos, bias=False)

    def __call__(self, x, positions, cache, left):
        scores = attention_scores(
            self.in_proj(x),
            self.linear_pos(positions),
            self.cfg,
            cache=cache,
            left=left,
        )
        return mx.softmax(scores, axis=-1)


class SelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.in_proj = nn.Linear(cfg.dim, cfg.heads * cfg.value)
        self.out_proj = nn.Linear(cfg.heads * cfg.value, cfg.dim)

    def __call__(self, x, weights, cache, key, left):
        values = _history(self.in_proj(x), cache, key, left)
        y = weights @ split_heads(values, weights.shape[0])
        return self.out_proj(y.swapaxes(0, 1).flatten(1))


class NonlinearAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        hidden = dim * 3 // 4
        self.in_proj = nn.Linear(dim, 3 * hidden)
        self.out_proj = nn.Linear(hidden, dim)

    def __call__(self, x, weights, cache, left):
        gate, value, out = mx.split(self.in_proj(x), 3, axis=-1)
        y = weights[0] @ _history(value * mx.tanh(gate), cache, "nonlinear", left)
        return self.out_proj(y * out)


class ChunkConv(nn.Module):
    def __init__(self, dim, kernel):
        super().__init__()
        self.causal_conv = nn.Conv1d(dim, dim, kernel // 2 + 1, groups=dim)
        self.chunkwise_conv = nn.Conv1d(
            dim, dim, kernel, padding=kernel // 2, groups=dim
        )
        self.chunkwise_conv_scale = mx.zeros((2, dim, kernel))

    def __call__(self, x, cache, key):
        # Full context uses one chunk. Both edge corrections apply where they overlap.
        n = x.shape[0]
        k = self.chunkwise_conv_scale.shape[-1]
        left, right = self.chunkwise_conv_scale.transpose(0, 2, 1)
        extra = max(0, n - k)
        left = mx.pad(left, [(0, extra), (0, 0)])[:n]
        right = mx.pad(right, [(extra, 0), (0, 0)])[-n:]
        scale = 1 + left + right
        history = (
            mx.pad(x, [(k // 2, 0), (0, 0)])
            if cache is None or key not in cache
            else mx.concatenate([cache[key], x])
        )
        if cache is not None:
            cache[key] = history[-(k // 2) :]
        causal = self.causal_conv(history[None])
        return causal[0] + self.chunkwise_conv(x[None])[0] * scale


class Convolution(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.in_proj = nn.Linear(cfg.dim, cfg.dim * 2)
        self.depthwise_conv = ChunkConv(cfg.dim, cfg.kernel)
        self.out_proj = nn.Linear(cfg.dim, cfg.dim)

    def __call__(self, x, cache, key):
        v, gate = mx.split(self.in_proj(x), 2, axis=-1)
        return self.out_proj(
            swoosh_r(self.depthwise_conv(v * mx.sigmoid(gate), cache, key))
        )


class Bypass(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.bypass_scale = mx.zeros((dim,))

    def __call__(self, original, x):
        return original + (x - original) * self.bypass_scale


class ZipLayer(nn.Module):
    def __init__(self, cfg, pos_dim):
        super().__init__()
        self.self_attn_weights = AttentionWeights(cfg, pos_dim)
        self.self_attn1 = SelfAttention(cfg)
        self.self_attn2 = SelfAttention(cfg)
        self.nonlin_attention = NonlinearAttention(cfg.dim)
        self.feed_forward1 = FeedForward(cfg.dim, cfg.ff * 3 // 4)
        self.feed_forward2 = FeedForward(cfg.dim, cfg.ff)
        self.feed_forward3 = FeedForward(cfg.dim, cfg.ff * 5 // 4)
        self.conv_module1 = Convolution(cfg)
        self.conv_module2 = Convolution(cfg)
        self.bypass_mid = Bypass(cfg.dim)
        self.bypass = Bypass(cfg.dim)
        self.norm = BiasNorm(cfg.dim)

    def __call__(self, x, positions, cache, left):
        original = x
        weights = self.self_attn_weights(x, positions, cache, left)
        x = x + self.feed_forward1(x)
        x = x + self.nonlin_attention(x, weights, cache, left)
        x = x + self.self_attn1(x, weights, cache, "value1", left)
        x = x + self.conv_module1(x, cache, "conv1")
        x = self.bypass_mid(original, x + self.feed_forward2(x))
        x = x + self.self_attn2(x, weights, cache, "value2", left)
        x = x + self.conv_module2(x, cache, "conv2")
        return self.bypass(original, self.norm(x + self.feed_forward3(x)))


class Downsample(nn.Module):
    def __init__(self, factor):
        super().__init__()
        self.bias = mx.zeros((factor,))

    def __call__(self, x):
        factor = self.bias.size
        y = pad_time(x, factor).reshape(-1, factor, x.shape[-1])
        return (mx.softmax(self.bias)[:, None] * y).sum(axis=1)


class ZipStack(nn.Module):
    def __init__(self, cfg, pos_dim, left):
        super().__init__()
        self.dim = cfg.dim
        self.factor = cfg.factor
        self.pos_dim = pos_dim
        self.left = left // cfg.factor
        if cfg.factor > 1:
            self.downsample = Downsample(cfg.factor)
            self.out_combiner = Bypass(cfg.dim)
        self.layers = [ZipLayer(cfg, pos_dim) for _ in range(cfg.layers)]

    def __call__(self, x, cache):
        if x.shape[-1] < self.dim:
            x = mx.pad(x, [(0, 0), (0, self.dim - x.shape[-1])])
        original = x[:, : self.dim]
        x = self.downsample(original) if self.factor > 1 else original
        past = cache[0]["key"].shape[0] if cache and "key" in cache[0] else 0
        positions = relative_positions(x.shape[0], self.pos_dim, past)
        for i, layer in enumerate(self.layers):
            x = layer(x, positions, cache[i] if cache else None, self.left)
        if self.factor > 1:
            x = self.out_combiner(
                original, mx.repeat(x, self.factor, axis=0)[: original.shape[0]]
            )
        return x


class Zipformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.encoders = [
            ZipStack(cfg, config.pos_dim, config.left_context) for cfg in config.stacks
        ]
        self.downsample_output = Downsample(config.output_factor)

    def __call__(self, x, cache=None):
        # Retain the last output at each channel width as the stacks narrow.
        outputs = []
        for i, encoder in enumerate(self.encoders):
            x = encoder(x, cache[i] if cache else None)
            outputs.append(x)
        pieces, width = [], 0
        for output in reversed(outputs):
            if output.shape[-1] > width:
                pieces.append(output[:, width:])
                width = output.shape[-1]
        return self.downsample_output(mx.concatenate(pieces, axis=-1))
