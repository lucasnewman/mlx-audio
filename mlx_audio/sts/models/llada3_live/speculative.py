"""Greedy block-diffusion drafts with causal verification on the same backbone."""

import mlx.core as mx
from mlx import nn

from mlx_audio.lm.models.bailing_moe_v3 import _l2_normalize
from mlx_audio.lm.models.cache import KVCache
from mlx_audio.lm.models.gated_delta import gated_delta_kernel, gated_delta_ops


class _PreviewKV:
    """Expose the entire draft to MLA without writing into committed KV storage."""

    def __init__(self, cache):
        self.cache = cache
        self.offset = cache.offset

    def make_mask(self, *args, **kwargs):
        return None

    def update_and_fetch(self, keys, values):
        k, v = self.cache.state
        return mx.concatenate([k, keys], axis=2), mx.concatenate([v, values], axis=2)


def _preview_kda(layer, x, cache):
    b, n, _ = x.shape
    a = layer.args
    shape = (b, n, a.num_attention_heads, a.head_dim)
    width = a.short_conv_kernel_size - 1
    projected = []
    for i, name in enumerate("qkv"):
        raw = getattr(layer, name + "_proj")(x)
        left = mx.concatenate([cache[i], raw], axis=1)
        right = mx.pad(raw[:, 1:], [(0, 0), (0, width), (0, 0)])
        past = getattr(layer, name + "_conv1d")(left)
        future = getattr(layer, name + "_conv1d_right")(right.astype(mx.float32))
        projected.append(nn.silu(past + future).astype(x.dtype).reshape(shape))
    q, k, v = projected
    q = _l2_normalize(q) * a.head_dim**-0.5
    k = _l2_normalize(k)
    v = v.astype(mx.float32)
    rate = mx.exp(layer.A_log.astype(mx.float32))[:, None]
    gate = (layer.f_proj(x).astype(mx.float32) + layer.dt_bias).reshape(shape)
    decay = mx.exp(a.kda_lower_bound * mx.sigmoid(rate * gate))
    beta = mx.sigmoid(layer.b_proj(x).astype(mx.float32))
    scan = gated_delta_ops
    if (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and a.head_dim % 32 == 0
    ):
        scan = gated_delta_kernel
    out, _ = scan(q, k, v, decay, beta, cache[3])
    # Query i reads the reverse state *before* writing i. Shift the reverse
    # queries by one, so the current row is counted only by the forward scan.
    reverse, _ = scan(
        q[:, :-1][:, ::-1],
        k[:, 1:][:, ::-1],
        v[:, 1:][:, ::-1],
        decay[:, 1:][:, ::-1],
        beta[:, 1:][:, ::-1],
        mx.zeros_like(cache[3]),
    )
    out = out + mx.pad(reverse[:, ::-1], [(0, 0), (0, 1), (0, 0), (0, 0)])
    out = mx.fast.rms_norm(
        out.astype(x.dtype).astype(mx.float32),
        layer.o_norm.weight.astype(mx.float32),
        a.rms_norm_eps,
    )
    out = out * mx.sigmoid(layer.g_proj(x).reshape(shape).astype(mx.float32))
    return layer.o_proj(out.astype(x.dtype).flatten(2))


def draft_block(thinker, cache, anchor):
    model = thinker.language_model.model
    x = thinker.embed([anchor] + [thinker.mask_id] * (thinker.block_size - 1))
    for layer, state in zip(model.layers, cache):
        h = layer.input_layernorm(x)
        if isinstance(state, KVCache):
            x = x + layer.attention(h, _PreviewKV(state))
        else:
            x = x + _preview_kda(layer.attention, h, state)
        x = x + layer.mlp(layer.post_attention_layernorm(x))
    return thinker.select(model.norm(x[:, 1:]))


def speculate(thinker, cache, anchor, stop, remaining):
    """Leave the last emitted ID pending, as in the single-token decode loop."""
    model = thinker.language_model.model
    draft = draft_block(thinker, cache, anchor)
    block = mx.concatenate([mx.array([anchor]), draft])[None]
    # Verification writes a full causal tile. Keep recurrent states by reference
    # so that a rejected suffix never reaches the next chunk.
    saved = [(s, s.state.copy()) for s in cache if not isinstance(s, KVCache)]
    target = thinker.select(model(block, cache=cache))
    mx.eval(draft, target)
    proposed = draft.tolist()
    emitted = []
    for i, token in enumerate(target.tolist()):
        emitted.append(token)
        if (
            token == stop
            or len(emitted) == remaining
            or i == len(proposed)
            or token != proposed[i]
        ):
            break
    if len(emitted) < thinker.block_size:
        for state, previous in saved:
            state.state = previous
        for state in cache:
            if isinstance(state, KVCache):
                state.trim(thinker.block_size)
        model(block[:, : len(emitted)], cache=cache)
    return emitted
