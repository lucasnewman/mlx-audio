"""Static batches of independent Phonon utterances."""

import math
import time
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

from mlx_audio.tts.models.base import BatchGenerationResult

from .conditioners import TokenizedText
from .pocket_tts import _format_duration, prepare_text_prompt, split_into_best_sentences


@dataclass
class _Sentence:
    prompt: mx.array
    limit: int
    tail: int


def _sentences(model, text, tail):
    conditioner = model.flow_lm.conditioner
    for chunk in split_into_best_sentences(conditioner.tokenizer, text):
        _, guess = prepare_text_prompt(chunk)
        limit = int((len(chunk.split()) + 2) * model.mimi.frame_rate)
        yield _Sentence(
            model._prepare_text_tokens(chunk).tokens,
            limit,
            guess + 2 if tail is None else tail,
        )


def _speaker(model, pipeline, voice, ref_audio, verbose):
    prompt = model._resolve_audio_prompt(voice, ref_audio, verbose)
    if pipeline.voices is not None:
        idx = model.flow_lm.voice_name.index_for_voice(prompt)
        return pipeline.voices[idx], ()
    if isinstance(prompt, Path) and prompt == pipeline._default_voice:
        prefix = pipeline._default_prefix(model)
        if prefix is not None:
            return None, prefix
    state = model.get_state_for_audio_prompt(prompt)
    prefix = (
        tuple(c.state for c in state["flow_cache"])
        if model._get_flow_cache_num_frames(state)
        else ()
    )
    return None, prefix


def _compile(flow, codec):
    from .phonon import _compile_for_weights

    def predict(cond, noise, ctl, raw, cache, count):
        latents = []
        for _ in range(count):
            ctl, raw, latent, cache = flow.step(cond, noise, ctl, raw, cache)
            latents.append(latent)
        return latents, ctl, raw, cache

    def decode(latents, start, state):
        return codec.decode(latents, start, state, initial=len(latents) == 2)

    return _compile_for_weights(predict), _compile_for_weights(decode)


def _prefill(pipeline, rows, capacity):
    # Right padding is invisible to causal attention. Each decoder row
    # resumes at its real text length, including its own speaker prefix.
    tokens = [s.prompt for s, _, _ in rows]
    prefixes = [prefix for _, _, prefix in rows]
    lengths = [x.shape[1] for x in tokens]
    offsets = {p[0][0].shape[2] if p else 0 for p in prefixes}

    def embed(ids):
        return pipeline.conditioner(TokenizedText(ids)).astype(mx.float32)

    # Very short prompts use a different attention implementation. Preserve
    # their exact shape and never pad between different speaker prefixes.
    if len(rows) == 1 or len(offsets) != 1 or min(lengths) <= 8:
        caches = [
            pipeline.prefill(embed(x), capacity, p) for x, p in zip(tokens, prefixes)
        ]
        return [mx.stack(layer) for layer in zip(*caches)]

    # MLX can change FP32 accumulation order at 512 flattened tokens.
    # Limit the prompt projections only. All rows still decode together.
    width = max(lengths)
    group = max(1, 511 // width)
    if len(rows) > group:
        caches = [
            _prefill(pipeline, rows[i : i + group], capacity)
            for i in range(0, len(rows), group)
        ]
        return [mx.concatenate(layer) for layer in zip(*caches)]

    def combine(parts):
        if all(x is parts[0] for x in parts):
            return mx.broadcast_to(parts[0], (len(parts), *parts[0].shape[1:]))
        return mx.concatenate(parts, axis=0)

    prefix = tuple(
        tuple(combine(pair) for pair in zip(*layer)) for layer in zip(*prefixes)
    )
    ids = mx.concatenate(
        [
            mx.pad(x, [(0, 0), (0, width - n)]) if n < width else x
            for x, n in zip(tokens, lengths)
        ]
    )
    return pipeline.prefill(embed(ids), capacity, prefix)


def _packets(model, pipeline, rows, temperatures):
    from .phonon import _MIN_CAPACITY

    if not hasattr(pipeline._local, "batch"):
        pipeline._local.batch = _compile(pipeline.flow, pipeline.codec)
    predict, decode = pipeline._local.batch
    conditions, controls, noises = [], [], []
    size = len(rows)
    limit = max(s.limit for s, _, _ in rows)
    lengths = [
        s.prompt.shape[1] + (prefix[0][0].shape[2] if prefix else 0)
        for s, _, prefix in rows
    ]
    required = max(length + s.limit for length, (s, _, _) in zip(lengths, rows))
    capacity = max(_MIN_CAPACITY, 1 << (required - 1).bit_length())
    cache = _prefill(pipeline, rows, capacity)
    for (s, voice, _), length in zip(rows, lengths):
        cond = model.flow_lm._conditioning_embedding
        if voice is not None:
            cond = voice.astype(mx.float32) + cond
        conditions.append(cond.astype(mx.float32).reshape(-1))
        controls.append([0, length, s.limit, s.tail, model.eos_threshold])
        # Each row consumes one independent random draw. Padding after the
        # draw keeps the samples independent of other rows' lengths and EOS.
        noises.append(
            mx.pad(mx.random.normal((s.limit, 32)), [(0, limit - s.limit), (0, 0)])
        )
    std = mx.array([math.sqrt(t) for t in temperatures], mx.float32)
    noise = mx.stack(noises) * std[:, None, None]
    cond = mx.stack(conditions)
    ctl = mx.array(controls, mx.float32)
    raw = mx.broadcast_to(pipeline.bos, (size, 32))
    previous = mx.broadcast_to(pipeline.silence, (size, 32))
    state = [mx.broadcast_to(x, (size,) + x.shape) for x in pipeline.empty]
    mx.async_eval(cache, noise, cond, ctl)
    # A decoded frame needs 1,920 x 32 FP32 values before the final
    # convolution. Aim for at most 256 frames (60 MiB) per activation,
    # retaining at least one four-step tile for large batches.
    tile = 4
    group = min(pipeline.count, max(1, 256 // (size * tile)) * tile)
    start = 0
    while start < limit:
        first = ctl
        count = 1 if start == 0 else group
        frames = [previous]
        for step in range(0, count, tile):
            chunk, ctl, raw, cache = predict(
                cond, noise, ctl, raw, cache, min(count - step, tile)
            )
            frames.extend(chunk)
            if count > tile:
                mx.async_eval(chunk, ctl, raw, cache)
        previous = frames[-1]
        pcm, state = decode(frames, first, state)
        mx.eval(pcm, state, ctl, cache, raw, previous)
        stops = [int(x) for x in ctl[:, 2].tolist()]
        yield start, pcm, stops
        start += count
        limit = max(stops)


def generate(
    model,
    texts,
    voices,
    ref_audios,
    temperature,
    stream,
    streaming_interval,
    frames_after_eos,
    verbose,
    kwargs,
):
    if isinstance(texts, str):
        raise TypeError("Pass a list of strings to batch_generate.")
    n = len(texts)
    if voices is None:
        voices = [None] * n
    if ref_audios is None:
        ref_audios = [None] * n
    if (
        isinstance(voices, str)
        or isinstance(ref_audios, str)
        or len(voices) != n
        or len(ref_audios) != n
    ):
        raise ValueError("voices and ref_audios must have the same length as texts.")
    if isinstance(temperature, (list, tuple)):
        temperatures = list(temperature)
        if len(temperatures) != n:
            raise ValueError("temperature must have the same length as texts.")
    else:
        temperatures = [model.temp if temperature is None else temperature] * n
    if any(not math.isfinite(t) or t < 0 for t in temperatures):
        raise ValueError("Each temperature must be finite and >= 0.")
    if not n:
        return
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Each prompt must be a nonempty string.")
    start = time.perf_counter()
    rate = model.sample_rate
    token_counts = [len(t.split()) for t in texts]

    def result(idx, audio, final):
        return BatchGenerationResult(
            audio=audio,
            sequence_idx=idx,
            samples=audio.size,
            sample_rate=rate,
            token_count=token_counts[idx],
            audio_duration=_format_duration(audio.size / rate),
            processing_time_seconds=time.perf_counter() - start,
            peak_memory_usage=mx.get_peak_memory() / 1e9,
            is_streaming_chunk=stream,
            is_final_chunk=final,
        )

    def serial():
        for i, text in enumerate(texts):
            for part in model.generate(
                text,
                voice=voices[i],
                ref_audio=ref_audios[i],
                temperature=temperatures[i],
                stream=stream,
                streaming_interval=streaming_interval,
                frames_after_eos=frames_after_eos,
                verbose=verbose,
                **kwargs,
            ):
                yield BatchGenerationResult(
                    audio=part.audio,
                    sequence_idx=i,
                    samples=part.samples,
                    sample_rate=part.sample_rate,
                    token_count=part.token_count,
                    audio_duration=part.audio_duration,
                    processing_time_seconds=part.processing_time_seconds,
                    peak_memory_usage=part.peak_memory_usage,
                    is_streaming_chunk=part.is_streaming_chunk,
                    is_final_chunk=not stream or part.is_final_chunk,
                )

    # Keep one request on generate(). The specialized batch path never
    # mutates the model's sampling settings or Mimi streaming state.
    if (
        n == 1
        or not model._can_accelerate()
        or kwargs.get("noise_clamp") is not None
        or kwargs.get("lsd_decode_steps") not in (None, 1)
        or kwargs.get("eos_threshold") is not None
    ):
        yield from serial()
        return
    model._validate_sampling()
    model._prepare_for_inference(eager=False)
    job = model._phonon_warmup
    if job is not None and job.pending:
        # A lazy loader starts paused. A batch needs the shared weights
        # before it can trace its own two decoder programs.
        job.resume()
        job.future.result()
    pipeline = job.pipeline if job is not None else None
    if pipeline is None:
        yield from serial()
        return
    sentences = [list(_sentences(model, text, frames_after_eos)) for text in texts]
    if any(
        not (
            0 < s.prompt.shape[1] <= 256
            and 0 < s.limit <= 1024
            and isinstance(s.tail, int)
            and 0 <= s.tail <= 1024
        )
        for parts in sentences
        for s in parts
    ):
        yield from serial()
        return
    speakers = [
        _speaker(model, pipeline, v, r, verbose) for v, r in zip(voices, ref_audios)
    ]
    if any(prefix and prefix[0][0].shape[2] > 1024 for _, prefix in speakers):
        yield from serial()
        return
    buffers = [[] for _ in texts]
    finished = set()
    interval = (
        max(1, math.ceil(int(rate * streaming_interval) / model.mimi.frame_size))
        if stream
        else 0
    )
    for j in range(max(map(len, sentences))):
        indices = [i for i, parts in enumerate(sentences) if j < len(parts)]
        rows = [(sentences[i][j], *speakers[i]) for i in indices]
        # A later sentence can have fewer active rows in a different layout.
        active_temp = [temperatures[i] for i in indices]
        for offset, pcm, stops in _packets(model, pipeline, rows, active_temp):
            for row, i in enumerate(indices):
                if i in finished:
                    continue
                count = min(pcm.shape[1], stops[row] - offset)
                buf = buffers[i]
                if count > 0:
                    audio = pcm[row, :count].reshape(-1)
                    if not stream:
                        buf.append(audio)
                        continue
                    for frame in mx.split(audio, count):
                        buf.append(frame)
                        if len(buf) >= interval:
                            yield result(i, _join(buf), False)
                            buf.clear()
                # EOS may fall at the very first position of a new block.
                # Deliver each final marker once, even for an empty tail.
                if (
                    stream
                    and stops[row] <= offset + pcm.shape[1]
                    and j + 1 == len(sentences[i])
                ):
                    finished.add(i)
                    yield result(i, _join(buf), True)
                    buf.clear()
    if not stream:
        for i, buf in enumerate(buffers):
            yield result(i, _join(buf), True)


def _join(buf):
    if not buf:
        return mx.zeros((0,), mx.float32)
    return mx.concatenate(buf) if len(buf) > 1 else buf[0]
