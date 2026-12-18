"""Dense and quantized grouped inference for the small English Phonon models."""

import itertools
import logging
import threading
import time
from concurrent.futures import CancelledError, ThreadPoolExecutor, wait
from functools import partial
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from . import kernels
from .model import Codec, Flow, check_layout
from .quantized import Packed

# Allow cached Metal programs to become ready during eager model loading.
# A shader cache miss can take seconds, so never wait for the full build.
_WARMUP_BUDGET = 0.06
# Bound optional eager work on slower devices. The first pass traces the
# local decoder. Replays use only already compiled programs and scratch state.
_LOCAL_PRIME_BUDGET = 0.040
_LOCAL_PASSES = 5
_YIELD_TIMEOUT = 0.15
# Share a warmed trace across short and medium sentences. A prompt and
# its generation allowance can exceed 256 positions even for 16 words.
_MIN_CAPACITY = 512
_SHORT_PROMPT_SIZE = 32
_PROMPT_SIZE = 64


def prepare(model, count):
    """Specialize only projections with a supported shape and packing."""
    lm, mimi = model.config.flow_lm, model.config.mimi
    voice = model.flow_lm.voice_name
    width = lm.transformer.d_model
    if lm.flow_type == "lsd":
        if voice is None or len(voice.names) != 9 or width != 256:
            return None
        ff_dim = 480
    elif lm.flow_type == "drifting":
        if voice is not None or width not in (256, 384):
            return None
        ff_dim = 4 * width
    else:
        return None
    if not (
        model.flow_lm._conditioning_embedding is not None
        and lm.ldim == 32
        and lm.flow.dim == 192
        and lm.flow.depth == 4
        and lm.transformer.hidden_scale * width == ff_dim
        and lm.transformer.gelu == "erf"
        and lm.transformer.num_heads * 64 == width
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
        check_layout(params, width, ff_dim)
    except ValueError:
        return None
    # Keep BF16 transformer matrices compact for the wider drifting models.
    # Their projections widen individual values in registers during the dot
    # product. Leave packed weights and their group metadata together.
    weights = {}
    for name, value in params.items():
        if (
            isinstance(value, mx.array)
            and mx.issubdtype(value.dtype, mx.floating)
            and not name.endswith((".scales", ".biases"))
        ):
            keep_bf16 = (
                lm.flow_type == "drifting"
                and name.startswith("flow_lm.transformer.")
                and value.ndim == 2
                and value.dtype == mx.bfloat16
            )
            weights[name] = mx.contiguous(
                value if keep_bf16 else value.astype(mx.float32)
            )
    mx.eval(weights)
    weights.update(
        {name: value for name, value in params.items() if isinstance(value, Packed)}
    )
    return Pipeline(model, weights, count)


class Warmup:
    """Compile on a private stream without publishing a partial pipeline."""

    def __init__(self, model, count, *, eager=True):
        self._idle = threading.Event()
        self._cancelled = threading.Event()
        if eager:
            self._idle.set()
        self.future = None
        try:
            # Materialize captured weights on their owning stream.
            pipeline = prepare(model, count)
            if pipeline is not None:
                self.future = pipeline.worker.submit(self._run, pipeline)
                if eager:
                    wait([self.future], timeout=_WARMUP_BUDGET)
                    # Only trace locally once the worker has built all shaders.
                    # A cache miss or a lazy load stays on the worker.
                    if self.pipeline is not None:
                        try:
                            if model is not None and model.flow_lm.voice_name is None:
                                pipeline.prime_speaker(model)
                            pipeline.prime(local=True)
                        except Exception:
                            logging.getLogger(__name__).warning(
                                "Phonon will use the prepared worker", exc_info=True
                            )
        except Exception:
            self.cancel()
            logging.getLogger(__name__).warning(
                "Phonon setup failed, using grouped MLX", exc_info=True
            )

    @property
    def pipeline(self):
        if self.future is not None and self.future.done():
            return self.future.result()
        return None

    @property
    def pending(self):
        return self.future is not None and not self.future.done()

    def cancel(self):
        self._cancelled.set()
        if self.future is not None:
            self.future.cancel()
            self.future = None
        self.resume()

    def pause(self):
        self._idle.clear()

    def resume(self):
        self._idle.set()

    def _yield_to_request(self):
        self._idle.wait(timeout=_YIELD_TIMEOUT)
        if self._cancelled.is_set():
            raise CancelledError

    def _run(self, pipeline):
        # MLX serializes Metal compilation with other GPU submissions. Give
        # immediate requests priority and yield between shader variants. Bound
        # the wait so a paused generator cannot starve the worker at shutdown.
        seen = set()

        def dispatch(signature, outputs):
            if signature not in seen:
                self._yield_to_request()
                # Queue each new variant without waiting for the GPU between
                # dispatches. warmup() evaluates the final dependent outputs.
                mx.async_eval(outputs)
                seen.add(signature)

        try:
            for count in (1, pipeline.count):
                self._yield_to_request()
                if not kernels.compatible_keys(count):
                    return
            token = kernels._warmup.set(dispatch)
            try:
                pipeline.warmup()
            finally:
                kernels._warmup.reset(token)
            # Trace only after all individual Metal programs are available.
            # The dispatch hook must never evaluate a tracer inside mx.compile.
            self._yield_to_request()
            pipeline.prime()
            return pipeline
        except CancelledError:
            return None
        except Exception:
            logging.getLogger(__name__).warning(
                "Phonon warmup failed, using grouped MLX", exc_info=True
            )


def _residual(x, layer, value):
    # Fuse the residual with the dense, bias-free prompt projections.
    # Packed and customized layers keep their own activation and weight rules.
    if type(layer) is nn.Linear and "bias" not in layer:
        return mx.addmm(x, value, layer.weight.T)
    return x + layer(value)


def _prefill(lm, prompt, capacity, prefix=(), *, angles=None):
    """Run the prompt transformer up to the last KV projection."""
    n = prompt.shape[1]
    offset = prefix[0][0].shape[2] if prefix else 0
    length = offset + n
    if angles is None:
        angles = kernels.prompt_angles(length)
    if length > min(capacity, angles.shape[0]):
        raise ValueError("Phonon prompt exceeds the prepared capacity")
    layers = lm.transformer.layers
    mid = min(2, len(layers))
    x, caches = _prompt_stage(layers, 0, mid, angles, capacity, prompt, prefix)
    if mid < len(layers):
        mx.async_eval(x, caches)
        _, tail = _prompt_stage(layers, mid, len(layers), angles, capacity, x, prefix)
        caches.extend(tail)
    return caches


def _prompt_stage(layers, start, end, angles, capacity, x, prefix, *, norms=None):
    size, n, width = x.shape
    length = n + (prefix[0][0].shape[2] if prefix else 0)
    mask = "causal" if n > 1 else None
    empty = mx.zeros((size, width // 64, 0, 64))
    caches = []
    for i in range(start, end):
        layer = layers[i]
        attn = layer.self_attn
        norm1, norm2 = norms[i] if norms is not None else (layer.norm1, layer.norm2)
        qkv = attn.in_proj(norm1(x))
        query, kv = kernels.pack_prompt(
            qkv, angles, prefix[i] if prefix else (empty, empty), capacity
        )
        caches.append(kv)
        if i == len(layers) - 1:
            break
        keys, values = (
            z.reshape(size, length, width // 64, 64).swapaxes(1, 2)
            for z in mx.split(kv[..., :length, :], 2, axis=-1)
        )
        out = mx.fast.scaled_dot_product_attention(
            query.swapaxes(1, 2), keys, values, scale=attn.scale, mask=mask
        )
        x = _residual(x, attn.out_proj, out.swapaxes(1, 2).reshape(x.shape))
        x = _residual(x, layer.linear2, layer.activation(layer.linear1(norm2(x))))
    return x, caches


def _compile_prompt(layers, angles, flow_layers):
    """Reuse two-layer traces within each prompt length range."""
    # All activations here are FP32. Reuse the flow decoder's FP32 norm
    # parameters and keep the original model and its projections untouched.
    params = [[mx.split(pair, 2) for pair in layer.norms] for layer in flow_layers]
    mx.eval(params)

    def norm(pair, eps):
        return lambda x: mx.fast.layer_norm(x, *pair, eps)

    norms = [
        (norm(first, layer.norm1.eps), norm(second, layer.norm2.eps))
        for layer, (first, second) in zip(layers, params)
    ]
    stages = [
        _compile_for_weights(
            partial(_prompt_stage, layers, i, i + 2, angles, _MIN_CAPACITY, norms=norms)
        )
        for i in range(0, len(layers), 2)
    ]

    def run(x, prefix):
        # Causal attention cannot see right padding. The flow decoder gets
        # the true length and overwrites the first padded slot on step zero.
        # Crossing 32 rows can change FP32 rounding for live tokens in MLX.
        n = x.shape[1]
        size = _SHORT_PROMPT_SIZE if n <= _SHORT_PROMPT_SIZE else _PROMPT_SIZE
        if n < size:
            x = mx.pad(x, [(0, 0), (0, size - n), (0, 0)])
        caches = []
        for stage in stages:
            x, kv = stage(x, prefix)
            caches.extend(kv)
            if stage is not stages[-1]:
                mx.async_eval(x, kv)
        return caches

    return run


_graph_ids = itertools.count()


def _compile_for_weights(fn):
    # These closures capture checkpoint-specific packed constants. A distinct
    # static argument prevents a trace from a previous model being reused
    # when compiled callables are destroyed and recreated across threads.
    graph_id = next(_graph_ids)
    local = threading.local()

    def run(*args):
        # MLX owns a compile cache per thread. Keep the matching Python
        # wrapper there too, so it can release its trace at worker teardown.
        if not hasattr(local, "compiled"):
            local.compiled = mx.compile(lambda _graph_id, *xs: fn(*xs))
        return local.compiled(graph_id, *args)

    return run


def _compile_block(flow, codec, count, *, initial=False):
    if initial:
        # The first prediction always starts at frame zero. Draw just its
        # noise vector and trace sampling, prediction and synthesis together.
        assert count == 1

        def first(cond, ctl, raw, previous, cache, state, key, std):
            key, sub = mx.random.split(key)
            noise = mx.random.normal((1, 32), key=sub) * std
            start = ctl
            ctl, raw, latent, cache = flow.step(cond, noise, ctl, raw, cache)
            pcm, state = codec.decode([previous, latent], start, state, initial=True)
            return [pcm[0]], ctl, raw, latent, cache, state, key

        return _compile_for_weights(first)

    # Trace four steps once per stream, then reuse the trace seven times.
    # Queue the first tile immediately and then two at a time so the GPU
    # can work while MLX builds the rest of the group.
    tile = 4 if count % 4 == 0 else count

    def predict(cond, noise, ctl, raw, cache):
        frames = []
        for _ in range(tile):
            ctl, raw, latent, cache = flow.step(cond, noise, ctl, raw, cache)
            frames.append(latent)
        return frames, ctl, raw, cache

    def decode(latents, start, state):
        pcm, state = codec.decode(latents, start, state)
        return [pcm[i] for i in range(count)], state

    def sample_noise(key, std, ctl, capacity):
        subs, key = kernels.frame_keys(key, count)
        noise = mx.vmap(lambda sub: mx.random.normal((32,), key=sub))(subs) * std
        noise = mx.slice_update(
            mx.zeros((capacity, 32)),
            noise,
            ctl[:1].astype(mx.int32),
            axes=(0,),
        )
        return noise, key

    sample = _compile_for_weights(sample_noise)
    flow_tile = _compile_for_weights(predict)
    packets = _compile_for_weights(decode)

    def group(cond, ctl, raw, previous, cache, state, key, std):
        noise, key = sample(key, std, ctl, cache[0].shape[0])
        start = ctl
        latents = [previous]
        for i in range(count // tile):
            frames, ctl, raw, cache = flow_tile(cond, noise, ctl, raw, cache)
            latents.extend(frames)
            if count > tile and i % 2 == 0:
                mx.async_eval(latents, ctl, raw, cache)
        pcm, state = packets(latents, start, state)
        return pcm, ctl, raw, latents[-1], cache, state, key

    return group


class Pipeline:
    def __init__(self, model, weights, count):
        lm = model.flow_lm
        self.width = lm.dim
        self.flow = Flow(model, weights)
        self.codec = Codec(weights)
        self.count = count
        self.bos = self.flow.bos
        self.silence = mx.zeros((32,))
        self.empty = self.codec.empty
        mx.eval(self.silence)
        # Finish the queued projection buffers before another thread uses them.
        mx.synchronize()
        self.conditioner = lm.conditioner
        self.angles = kernels.prompt_angles(1024 + 256)
        mx.eval(self.angles)
        self.prefill = partial(_prefill, lm, angles=self.angles)
        self._prompt_layers = None
        if not any(
            isinstance(w, Packed) for layer in self.flow.layers for w in layer.weights
        ):
            self._prompt_layers = lm.transformer.layers
        self.voices = None
        if lm.voice_name is not None:
            self.voices = tuple(
                lm.voice_name(mx.array([i], mx.int32))
                for i in range(len(lm.voice_name.names))
            )
            mx.eval(self.voices)
        self._speaker = None
        self._default_voice = (
            Path(model.config.model_path) / "default-voice.safetensors"
            if lm.voice_name is None and model.config.model_path
            else None
        )
        self.first = _compile_block(self.flow, self.codec, 1, initial=True)
        self.block = _compile_block(self.flow, self.codec, count)
        # A local stream is valid only on the thread that primed it. Other
        # callers share the worker's already prepared MLX traces.
        self._local = threading.local()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="phonon")

    def warmup(self):
        # One frame visits every projection. Use only private state and no
        # public random draws, prompts or model-owned streaming caches.
        # Metal binds small constant inputs differently from a full speaker
        # prefix. Trace the binding used by this checkpoint's default voice.
        offset = 16 if self.flow.direct else 0
        blank = mx.zeros((1, self.width // 64, offset, 64))
        kernels.pack_prompt(
            mx.zeros((1, 8, 3 * self.width)), self.angles, (blank, blank), offset + 8
        )
        ctl = mx.array([0, 1, 2, 0, 4], mx.float32)
        _, _, latent, _ = self.flow.step(
            mx.zeros((self.width,)),
            mx.zeros((1, 32)),
            ctl,
            self.bos,
            [mx.zeros((_MIN_CAPACITY, 2 * self.width)) for _ in range(6)],
        )
        # Warm both the rolling window and the empty-history attention tile.
        pair = [self.silence, latent]
        mx.eval(self.codec.decode(pair, ctl, self.empty))
        mx.eval(self.codec.decode(pair, ctl, self.empty, initial=True))

    def prime(self, *, local=False):
        """Prepare GPU programs for sampling and both decoder packet sizes."""
        # The worker only needs one active step to trace both packet sizes.
        # Use private arrays and a private random key on both threads.
        stop = self.count + 1 if local else 1
        args = (
            mx.zeros((self.width,)),
            mx.array([0, 1, stop, 0, 4], mx.float32),
            self.bos,
            self.silence,
            [mx.zeros((_MIN_CAPACITY, 2 * self.width)) for _ in range(6)],
            self.empty,
            mx.random.key(0),
            mx.array(1.0),
        )
        mx.eval(args)
        if not local:
            mx.async_eval(self.first(*args))
            mx.eval(self.block(*args))
            return

        # Prime tokenization and embedding lookup as well as the transformer
        # near the normal 50-token chunk size. No user text or voice is used.
        deadline = time.monotonic() + _LOCAL_PRIME_BUDGET
        tokens = self.conditioner.prepare(" test" * 48)
        prompt = self.conditioner(tokens).astype(mx.float32)
        prefix = self._speaker[1] if self._speaker is not None else ()
        offset = prefix[0][0].shape[2] if prefix else 0
        length = offset + prompt.shape[1]
        fast_prompt = None
        if (
            self._prompt_layers is not None
            and 8 < prompt.shape[1] <= _PROMPT_SIZE
            and offset + _PROMPT_SIZE <= _MIN_CAPACITY
        ):
            fast_prompt = _compile_prompt(
                self._prompt_layers, self.angles, self.flow.layers
            )
            if prompt.shape[1] > _SHORT_PROMPT_SIZE:
                mx.async_eval(fast_prompt(prompt[:, :_SHORT_PROMPT_SIZE], prefix))
            cache = fast_prompt(prompt, prefix)
        else:
            cache = self.prefill(prompt, max(_MIN_CAPACITY, length), prefix)
        mx.async_eval(cache, self.first(*args))
        stream = mx.new_stream(mx.gpu)
        with mx.stream(stream):
            for _ in range(_LOCAL_PASSES):
                mx.eval(self.block(*args))
                if time.monotonic() >= deadline:
                    break
        mx.synchronize()
        self._local.prompt = fast_prompt
        self._local.offset = offset
        self._local.stream = stream

    def _default_prefix(self, model):
        path = self._default_voice
        stat = path.stat()
        key = (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
        cached = self._speaker
        if cached is not None and cached[0] == key:
            return cached[1]

        prompt = model._load_audio_prompt(path)
        if not 0 < prompt.shape[1] <= 1024:
            return None
        caches = model.flow_lm.make_cache()
        model.flow_lm.transformer(prompt.astype(mx.float32), caches)
        prefix = tuple(c.state for c in caches)
        # Materialize before publishing to a caller on another stream.
        mx.eval(prefix)
        self._speaker = (key, prefix)
        return prefix

    def prime_speaker(self, model):
        # A missing or malformed optional sidecar must not break other voices.
        if self._default_voice is not None and self._default_voice.is_file():
            try:
                self._default_prefix(model)
            except Exception:
                logging.getLogger(__name__).debug(
                    "Unable to prepare the default voice", exc_info=True
                )

    def speaker_state(self, model, path):
        # Only the checkpoint's own sidecar may be retained by the pipeline.
        prefix = self._default_prefix(model) if path == self._default_voice else None
        if prefix is None:
            return model.get_state_for_audio_prompt(path)
        state = model.init_state()
        # A grouped sentence can grow its own cache without changing the
        # speaker state. Match the regular prefill's public RNG draw.
        for cache, pair in zip(state["flow_cache"], prefix):
            cache.state = pair
        mx.random.normal((1, model.flow_lm.ldim))
        return state

    def _decode(self, *args):
        batch = self.block(*args)
        # Only materialized arrays may leave the decoder thread.
        mx.eval(batch)
        return batch

    def _submit(self, stream, *args):
        """Return a callable that waits for this group, including on close."""
        if stream is None:
            return self.worker.submit(self._decode, *args).result

        with mx.stream(stream):
            batch = self.block(*args)
            mx.async_eval(batch)

        def finish():
            with mx.stream(stream):
                mx.eval(batch)
            return batch

        return finish

    def _start(self, model, voice, prepared, limit, tail, key, prefix):
        lm = model.flow_lm
        prompt = lm.conditioner(prepared).astype(mx.float32)
        n = prompt.shape[1] + (prefix[0][0].shape[2] if prefix else 0)
        cond = lm._conditioning_embedding
        if voice is not None:
            cond = voice.astype(mx.float32) + cond
        cond = cond.astype(mx.float32).reshape(-1)
        # KV writes stop at limit, while the last noise tile can extend
        # past it by count-1. Both arrays use the same capacity bucket.
        required = limit + max(n, self.count - 1)
        capacity = max(_MIN_CAPACITY, 1 << (required - 1).bit_length())
        ctl = mx.array([0, n, limit, tail, model.eos_threshold], mx.float32)
        fast_prompt = getattr(self._local, "prompt", None)
        # Short prompts use a different attention implementation. Keep them,
        # larger caches and other speaker lengths on the exact-shape path.
        if (
            fast_prompt is not None
            and 8 < prompt.shape[1] <= _PROMPT_SIZE
            and capacity == _MIN_CAPACITY
            and n - prompt.shape[1] == self._local.offset
        ):
            cache = fast_prompt(prompt, prefix)
        else:
            cache = self.prefill(prompt, capacity, prefix)
        # Prefill preserves the request axis. This decoder consumes one row.
        cache = [layer.squeeze(0) for layer in cache]
        # Start GPU prefill while the caller builds the first decoder graph.
        mx.async_eval(cache)
        std = mx.array(model.temp**0.5, mx.float32)
        batch = self.first(
            cond,
            ctl,
            self.bos,
            self.silence,
            cache,
            self.empty,
            key,
            std,
        )
        mx.eval(batch, cond, std)
        return batch, cond, std

    def generate(self, model, voice, prepared, limit, tail, prefix=()):
        # Keep public RNG draws on the caller, including the text prefill draw.
        mx.random.normal((1, 32))
        rng = mx.random.state
        stream = getattr(self._local, "stream", None)
        inputs = (model, voice, prepared, limit, tail, rng[0], prefix)
        if stream is None:
            # Resolve caller-owned lazy values before handing them off.
            mx.eval(prefix if voice is None else voice, prepared.tokens, rng[0])
            batch, cond, std = self.worker.submit(self._start, *inputs).result()
        else:
            batch, cond, std = self._start(*inputs)
        start = 0
        pending = None
        try:
            while start < limit:
                frames, ctl, raw, prev, cache, state, key = batch
                stop = int(ctl.tolist()[2])
                end = start + len(frames)
                # Deliver the first packet without waiting for another batch.
                # Subsequently overlap at most one group with packet delivery.
                args = (cond, ctl, raw, prev, cache, state)
                if start and end < stop:
                    pending = self._submit(stream, *args, key, std)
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
                job, pending = pending, None
                if changed and job is not None:
                    # Discard stale lookahead, surfacing any decoder error.
                    job()
                    job = None
                if job is None:
                    job = self._submit(stream, *args, key, std)
                batch = job()
                start = end
        finally:
            # Iterator.close() must also drain any in-flight work.
            if pending is not None:
                pending()
