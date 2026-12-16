"""Dense and quantized grouped inference for the nine-voice Phonon 4.5M model."""

import itertools
from functools import partial

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from . import kernels
from .model import Codec, Flow, check_layout
from .quantized import Packed


def prepare(model, count):
    """Specialize only projections with a supported shape and packing."""
    lm, mimi = model.config.flow_lm, model.config.mimi
    if not (
        model.flow_lm.voice_name is not None
        and len(model.flow_lm.voice_name.names) == 9
        and model.flow_lm._conditioning_embedding is not None
        and lm.flow_type == "lsd"
        and lm.ldim == 32
        and lm.flow.dim == 192
        and lm.flow.depth == 4
        and lm.transformer.d_model == 256
        and lm.transformer.hidden_scale == 1.875
        and lm.transformer.gelu == "erf"
        and lm.transformer.num_heads == 4
        and lm.transformer.num_layers == 6
        and lm.transformer.max_period == 10000
        and mimi.transformer.num_heads == 2
        and mimi.transformer.num_layers == 12
        and mimi.transformer.context == 250
        and mimi.transformer.max_period == 10000
        and mimi.gelu == "erf"
        and mimi.sample_rate == 24000
        and mimi.frame_rate == 12.5
        and tuple(mimi.seanet.ratios) == (6, 5, 4)
    ):
        return None
    params = dict(tree_flatten(model.parameters()))
    try:
        for name, layer in model.named_modules():
            if isinstance(layer, nn.QuantizedLinear):
                params[name + ".weight"] = Packed.from_layer(layer)
        check_layout(params)
    except ValueError:
        return None
    # If a future MLX release changes split(), keep using its own sampler.
    if not kernels.compatible_keys():
        return None
    # Preserve packed matrices and discard redundant entries for their
    # metadata. Embedding lookup and text prefill use the original modules.
    weights = {
        name: mx.contiguous(value.astype(mx.float32))
        for name, value in params.items()
        if isinstance(value, mx.array)
        and mx.issubdtype(value.dtype, mx.floating)
        and not name.endswith((".scales", ".biases"))
    }
    mx.eval(weights)
    weights.update(
        {name: value for name, value in params.items() if isinstance(value, Packed)}
    )
    return Pipeline(model, weights, count)


def _prefill(lm, prompt, capacity):
    # Keep the regular transformer for the prompt. Pack both halves of
    # each layer's KV state into one contiguous row per position.
    caches = lm.make_cache()
    lm.transformer(prompt, caches)
    n = prompt.shape[1]
    result = []
    for cache in caches:
        kv = mx.concatenate(
            [x[0].transpose(1, 0, 2).reshape(n, 256) for x in cache.state], axis=-1
        )
        result.append(mx.pad(kv, [(0, capacity - n), (0, 0)]))
    return result


_graph_ids = itertools.count()


def _compile_for_weights(fn):
    # These closures capture checkpoint-specific packed constants. A distinct
    # static argument prevents a trace from a previous model being reused
    # when compiled callables are destroyed and recreated across threads.
    compiled = mx.compile(lambda _graph_id, *args: fn(*args))
    return partial(compiled, next(_graph_ids))


def _compile_block(flow, codec, count):
    def group(cond, ctl, raw, previous, cache, state, key, std):
        subs, key = kernels.frame_keys(key, count)
        noise = mx.vmap(lambda sub: mx.random.normal((32,), key=sub))(subs) * std
        # The flow kernels index the noise by absolute frame number.
        noise = mx.slice_update(
            mx.zeros((cache[0].shape[0], 32)),
            noise,
            ctl[:1].astype(mx.int32),
            axes=(0,),
        )
        start = ctl
        latents = [previous]
        for _ in range(count):
            ctl, raw, previous, cache = flow.step(cond, noise, ctl, raw, cache)
            latents.append(previous)
        pcm, state = codec.decode(latents, start, state)
        # Materialize packet views as part of this evaluation as well.
        return [pcm[i] for i in range(count)], ctl, raw, previous, cache, state, key

    return _compile_for_weights(group)


class Pipeline:
    def __init__(self, model, weights, count):
        lm = model.flow_lm
        flow = Flow(model, weights)
        codec = Codec(weights)
        self.count = count
        self.bos, self.silence, self.empty = flow.bos, mx.zeros((32,)), codec.empty
        mx.eval(self.silence)
        self.prefill = _compile_for_weights(
            lambda x, capacity: _prefill(lm, x, capacity)
        )
        self.first = _compile_block(flow, codec, 1)
        self.stream = mx.new_thread_local_stream(mx.gpu)
        with mx.stream(self.stream):
            self.block = _compile_block(flow, codec, count)

    def _submit(self, *args):
        with mx.stream(self.stream):
            pending = self.block(*args)
            mx.async_eval(pending)
        return pending

    def generate(self, model, voice, prepared, limit, tail):
        lm = model.flow_lm
        prompt = lm.conditioner(prepared).astype(mx.float32)
        n = prompt.shape[1]
        cond = (voice.astype(mx.float32) + lm._conditioning_embedding).reshape(256)
        # KV writes stop at limit, while the last noise tile can extend
        # past it by count-1. Both arrays use the same capacity bucket.
        required = limit + max(n, self.count - 1)
        capacity = max(256, 1 << (required - 1).bit_length())
        ctl = mx.array([0, n, limit, tail, model.eos_threshold], mx.float32)
        cache = self.prefill(prompt, capacity)
        # The normal text-only prefill consumes one draw before the BOS.
        mx.random.normal((1, 32))
        std = model.temp**0.5
        batch = self.first(
            cond,
            ctl,
            self.bos,
            self.silence,
            cache,
            self.empty,
            mx.random.state[0],
            std,
        )
        mx.eval(batch)
        rng = mx.random.state
        start = 0
        pending = None
        try:
            while start < limit:
                frames, ctl, raw, prev, cache, state, key = batch
                stop = int(ctl.tolist()[2])
                end = start + len(frames)
                # Deliver the first packet without waiting for another batch.
                # Subsequently overlap at most one group with packet delivery.
                if start and end < stop:
                    pending = self._submit(cond, ctl, raw, prev, cache, state, key, std)
                changed = False
                for i, frame in enumerate(frames):
                    if start + i >= stop:
                        break
                    mx.random.normal((1, 32))
                    expected = rng[0]
                    yield frame
                    changed |= rng[0] is not expected
                if end >= stop:
                    # EOS consumes one additional prediction unless capped.
                    if stop < limit:
                        mx.random.normal((1, 32))
                    return
                # A caller may draw or reseed between yields. The ordinary
                # sampler reads the current public key at each group boundary.
                if changed:
                    key = rng[0]
                    mx.eval(key)
                    pending = None
                if pending is None:
                    pending = self._submit(cond, ctl, raw, prev, cache, state, key, std)
                with mx.stream(self.stream):
                    mx.eval(pending)
                batch, pending = pending, None
                start = end
        finally:
            # Iterator.close() must also drain any in-flight work.
            mx.synchronize(self.stream)
