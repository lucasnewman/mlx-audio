"""Dense and quantized grouped inference for the small English Phonon models."""

import itertools
import logging
import threading
from concurrent.futures import CancelledError
from functools import partial

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from ..pocket_tts import _MAX_PREFIX_FRAMES, _MAX_PROMPT_TOKENS
from . import kernels
from .model import Codec, Flow, check_weights, supported_layout
from .quantized import Packed

# Give cached shaders time to prepare, then let grouped MLX serve the request.
_WARMUP_BUDGET = 0.025
_YIELD_TIMEOUT = 0.15
# Share a warmed trace across short and medium sentences. A prompt and
# its generation allowance can exceed 256 positions even for 16 words.
_MIN_CAPACITY = 512
_TILE_FRAMES = 4


def prepare(model, count):
    """Specialize only projections with a supported shape and packing."""
    layout = supported_layout(model)
    if layout is None:
        return None
    params = dict(tree_flatten(model.parameters()))
    try:
        for name, layer in model.named_modules():
            if isinstance(layer, nn.QuantizedLinear):
                params[name + ".weight"] = Packed.from_layer(layer)
        check_weights(params, *layout)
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
                model.config.flow_lm.flow_type == "drifting"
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
        self._thread = None
        self._pipeline = None
        try:
            # Materialize captured weights on their owning stream.
            pipeline = prepare(model, count)
            if pipeline is None:
                return
            # A regular thread can observe main-thread shutdown between
            # shaders. Python joins executor workers before that point.
            thread = threading.Thread(
                target=self._run, args=(pipeline,), name="phonon-warmup", daemon=False
            )
            thread.start()
            self._thread = thread
        except Exception:
            logging.getLogger(__name__).warning(
                "Phonon setup failed, using grouped MLX", exc_info=True
            )
            return

        # Only trace locally when cached shaders finish within the load budget.
        if not eager or self.wait(_WARMUP_BUDGET) is None:
            return
        try:
            if model is not None and model.flow_lm.voice_name is None:
                pipeline.prime_speaker(model)
            pipeline.prime()
        except Exception:
            self._pipeline = None
            logging.getLogger(__name__).warning(
                "Phonon priming failed, using grouped MLX", exc_info=True
            )

    @property
    def pipeline(self):
        return None if self._cancelled.is_set() else self._pipeline

    @property
    def pending(self):
        return self._thread is not None and self._thread.is_alive()

    def wait(self, timeout=None):
        """Let a paused worker finish when the loader or a batch can wait."""
        if self._thread is not None:
            self.resume()
            self._thread.join(timeout)
        return self.pipeline

    def cancel(self):
        self._cancelled.set()
        self.resume()

    def pause(self):
        self._idle.clear()

    def resume(self):
        self._idle.set()

    def _yield_to_request(self):
        self._idle.wait(timeout=_YIELD_TIMEOUT)
        if self._cancelled.is_set() or not threading.main_thread().is_alive():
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
            self._yield_to_request()
            self._pipeline = pipeline
        except CancelledError:
            return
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
    size, n, width = prompt.shape
    offset = prefix[0][0].shape[2] if prefix else 0
    length = offset + n
    if angles is None:
        angles = kernels.prompt_angles(length)
    if length > min(capacity, angles.shape[0]):
        raise ValueError("Phonon prompt exceeds the prepared capacity")
    layers = lm.transformer.layers
    mask = "causal" if n > 1 else None
    empty = mx.zeros((size, width // 64, 0, 64))
    caches = []
    x = prompt
    for i, layer in enumerate(layers):
        attn = layer.self_attn
        qkv = attn.in_proj(layer.norm1(x))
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
        x = _residual(x, layer.linear2, layer.activation(layer.linear1(layer.norm2(x))))
        if i == 1:
            # Start the first two layers while building the rest of the prompt.
            mx.async_eval(x, caches)
    return caches


_graph_ids = itertools.count()


def _compile_for_weights(fn):
    # These closures capture checkpoint-specific packed constants. A distinct
    # static argument prevents a trace from a previous model being reused
    # when compiled callables are destroyed and recreated across threads.
    graph_id = next(_graph_ids)
    local = threading.local()

    def run(*args):
        # MLX owns a compile cache per thread. Keep the matching Python
        # wrapper there too, so it can release its trace when the caller exits.
        if not hasattr(local, "compiled"):
            local.compiled = mx.compile(lambda _graph_id, *xs: fn(*xs))
        return local.compiled(graph_id, *args)

    return run


def _compile_group(flow, codec, *, batched):
    """Reuse the same prediction tiles and Mimi decode for one or more rows."""

    def predict(cond, noise, ctl, raw, cache, steps):
        frames = []
        for _ in range(steps):
            ctl, raw, latent, cache = flow.step(cond, noise, ctl, raw, cache)
            frames.append(latent)
        return frames, ctl, raw, cache

    def decode(latents, start, state):
        # The single-row first frame is traced separately with its sampler.
        initial = batched and len(latents) == 2
        pcm, state = codec.decode(latents, start, state, initial=initial)
        if not batched:
            pcm = [pcm[i] for i in range(len(latents) - 1)]
        return pcm, state

    flow_tile = _compile_for_weights(predict)
    packets = _compile_for_weights(decode)

    def group(cond, noise, ctl, raw, previous, cache, state, count):
        start = ctl
        latents = [previous]
        # Groups use full tiles except for the first frame and short blocks.
        tile = _TILE_FRAMES if count % _TILE_FRAMES == 0 else count
        for i in range(count // tile):
            chunk, ctl, raw, cache = flow_tile(cond, noise, ctl, raw, cache, tile)
            latents.extend(chunk)
            # Queue each batch tile immediately. Single requests queue the
            # first tile, then pairs to amortize dispatch overhead.
            if count > tile and (batched or i % 2 == 0):
                mx.async_eval(chunk if batched else latents, ctl, raw, cache)
        pcm, state = packets(latents, start, state)
        return pcm, ctl, raw, latents[-1], cache, state

    return group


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
    decode = _compile_group(flow, codec, batched=False)

    def group(cond, ctl, raw, previous, cache, state, key, std):
        noise, key = sample(key, std, ctl, cache[0].shape[0])
        return (*decode(cond, noise, ctl, raw, previous, cache, state, count), key)

    return group


def _capacity(required):
    return max(_MIN_CAPACITY, 1 << (required - 1).bit_length())


def _condition(model, voice):
    cond = model.flow_lm._conditioning_embedding
    if voice is not None:
        cond = voice.astype(mx.float32) + cond
    return cond.astype(mx.float32).reshape(-1)


def _emit_frames(frames, start, stop, limit):
    """Advance the public RNG only for predictions consumed by the caller."""
    rng = mx.random.state
    changed = False
    for i, frame in enumerate(frames):
        if start + i >= stop:
            break
        mx.random.normal((1, 32))
        expected = rng[0]
        yield frame
        changed |= rng[0] is not expected
    if start + len(frames) >= stop:
        # EOS consumes one additional prediction unless capped.
        if stop < limit:
            mx.random.normal((1, 32))
    elif changed:
        # A caller drew or reseeded between yields. Restart the next group
        # with the caller's current key, including any subsequent frame draws.
        mx.eval(rng[0])
        return rng[0]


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
        self.angles = kernels.prompt_angles(_MAX_PREFIX_FRAMES + _MAX_PROMPT_TOKENS)
        mx.eval(self.angles)
        self.prefill = partial(_prefill, lm, angles=self.angles)
        self.voices = None
        if lm.voice_name is not None:
            self.voices = tuple(
                lm.voice_name(mx.array([i], mx.int32))
                for i in range(len(lm.voice_name.names))
            )
            mx.eval(self.voices)
        self._speaker = None
        self.first = _compile_block(self.flow, self.codec, 1, initial=True)
        self.block = _compile_block(self.flow, self.codec, count)
        self.batch_block = _compile_group(self.flow, self.codec, batched=True)
        self._decode_stream = mx.new_thread_local_stream(mx.gpu)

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
            [mx.zeros((_MIN_CAPACITY, 2 * self.width)) for _ in self.flow.layers],
        )
        # Warm both the rolling window and the empty-history attention tile.
        pair = [self.silence, latent]
        mx.eval(self.codec.decode(pair, ctl, self.empty))
        mx.eval(self.codec.decode(pair, ctl, self.empty, initial=True))

    def prime(self):
        """Prime first audio on this thread without running scratch decoder groups."""
        # Trace the full group only after the first packet. Use a private
        # key here so priming leaves the public RNG untouched.
        args = (
            mx.zeros((self.width,)),
            mx.array([0, 1, 1, 0, 4], mx.float32),
            self.bos,
            self.silence,
            [mx.zeros((_MIN_CAPACITY, 2 * self.width)) for _ in self.flow.layers],
            self.empty,
            mx.random.key(0),
            mx.array(1.0),
        )
        mx.eval(args)
        # Prime tokenization and embedding lookup as well as the transformer
        # near the normal 50-token chunk size. No user text or voice is used.
        tokens = self.conditioner.prepare(" test" * 48)
        prompt = self.conditioner(tokens).astype(mx.float32)
        prefix = self._speaker.prefix if self._speaker is not None else ()
        offset = prefix[0][0].shape[2] if prefix else 0
        length = offset + prompt.shape[1]
        cache = self.prefill(prompt, max(_MIN_CAPACITY, length), prefix)
        mx.eval(cache, self.first(*args))

    def prime_speaker(self, model):
        # A missing or malformed optional sidecar must not break other voices.
        path = model._default_voice
        if path is not None and path.is_file():
            try:
                source = model._load_speaker(path, self)
                if source.supported:
                    model._prepare_speaker(source, self)
            except Exception:
                logging.getLogger(__name__).debug(
                    "Unable to prepare the default voice", exc_info=True
                )

    def _start(self, model, voice, prepared, limit, tail, sampling, key, prefix):
        lm = model.flow_lm
        prompt = lm.conditioner(prepared).astype(mx.float32)
        n = prompt.shape[1] + (prefix[0][0].shape[2] if prefix else 0)
        cond = _condition(model, voice)
        # KV writes stop at limit, while the last noise tile can extend
        # past it by count-1. Both arrays use the same capacity bucket.
        required = limit + max(n, self.count - 1)
        capacity = _capacity(required)
        ctl = mx.array([0, n, limit, tail, sampling.eos_threshold], mx.float32)
        cache = self.prefill(prompt, capacity, prefix)
        # Prefill preserves the request axis. This decoder consumes one row.
        cache = [layer.squeeze(0) for layer in cache]
        # Start GPU prefill while the caller builds the first decoder graph.
        mx.async_eval(cache)
        std = mx.array(sampling.temperature**0.5, mx.float32)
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

    def generate(self, model, voice, prepared, limit, tail, sampling, prefix=()):
        # Keep public RNG draws on the caller, including the text prefill draw.
        mx.random.normal((1, 32))
        batch, cond, std = self._start(
            model, voice, prepared, limit, tail, sampling, mx.random.state[0], prefix
        )
        start = 0
        while start < limit:
            frames, ctl, raw, prev, cache, state, key = batch
            stop = int(ctl.tolist()[2])
            end = start + len(frames)
            args = (cond, ctl, raw, prev, cache, state)
            # Deliver the first packet immediately. Later groups can overlap
            # playback without handing MLX arrays to a different thread.
            pending = None
            if start and end < stop:
                with mx.stream(self._decode_stream):
                    pending = self.block(*args, key, std)
                    mx.async_eval(pending)
            try:
                replacement = yield from _emit_frames(frames, start, stop, limit)
            finally:
                # Also drain on close or when the consumer changes the RNG.
                if pending is not None:
                    with mx.stream(self._decode_stream):
                        mx.eval(pending)
            if end >= stop:
                return
            if replacement is not None:
                key = replacement
                pending = None
            if pending is None:
                with mx.stream(self._decode_stream):
                    pending = self.block(*args, key, std)
                    mx.eval(pending)
            batch = pending
            start = end
