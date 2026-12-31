"""Static batches of independent Phonon utterances."""

import math
import time

import mlx.core as mx

from mlx_audio.tts.models.base import BatchGenerationResult

from .conditioners import TokenizedText
from .pocket_tts import _AudioChunkBuffer, _format_duration, _Request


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
    if len(offsets) != 1 or min(lengths) <= 8:
        caches = [
            pipeline.prefill(embed(x), capacity, p) for x, p in zip(tokens, prefixes)
        ]
        return [mx.concatenate(layer, axis=0) for layer in zip(*caches)]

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


def _packets(model, pipeline, rows, sampling):
    from .phonon import _TILE_FRAMES, _capacity, _condition

    conditions, controls, noises = [], [], []
    size = len(rows)
    limit = max(s.limit for s, _, _ in rows)
    lengths = [
        s.prompt.shape[1] + (prefix[0][0].shape[2] if prefix else 0)
        for s, _, prefix in rows
    ]
    required = max(length + s.limit for length, (s, _, _) in zip(lengths, rows))
    capacity = _capacity(required)
    cache = _prefill(pipeline, rows, capacity)
    for (s, voice, _), length, params in zip(rows, lengths, sampling):
        conditions.append(_condition(model, voice))
        controls.append([0, length, s.limit, s.tail, params.eos_threshold])
        # Each row consumes one independent random draw. Padding after the
        # draw keeps the samples independent of other rows' lengths and EOS.
        noises.append(
            mx.pad(mx.random.normal((s.limit, 32)), [(0, limit - s.limit), (0, 0)])
        )
    std = mx.array([math.sqrt(p.temperature) for p in sampling], mx.float32)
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
    tile = _TILE_FRAMES
    group = min(pipeline.count, max(1, 256 // (size * tile)) * tile)
    start = 0
    while start < limit:
        count = 1 if start == 0 else group
        pcm, ctl, raw, previous, cache, state = pipeline.batch_block(
            cond, noise, ctl, raw, previous, cache, state, count
        )
        mx.eval(pcm, state, ctl, cache, raw, previous)
        stops = [int(x) for x in ctl[:, 2].tolist()]
        yield start, pcm, stops
        start += count
        limit = max(stops)


def _prepare_batch(model, requests, tail, verbose, kwargs):
    # A single row and per-request sampling overrides use the serial path.
    if (
        len(requests) == 1
        or not model._can_accelerate()
        or kwargs.get("noise_clamp") is not None
        or kwargs.get("lsd_decode_steps") not in (None, 1)
        or kwargs.get("eos_threshold") is not None
    ):
        return None
    sentences = [list(model._sentences(req.text, tail)) for req in requests]
    if any(not s.supported for parts in sentences for s in parts):
        return None

    # Keep loaded prompts for serial fallback. Don't wait for compilation,
    # prefill a speaker or advance the RNG until all rows fit.
    job = model._phonon_warmup
    pipeline = job.pipeline if job is not None else None
    defaults = {}
    for req in requests:
        prompt = model._resolve_audio_prompt(req.voice, req.ref_audio, verbose)
        req.source = model._load_speaker(prompt, pipeline, defaults=defaults)
        if not req.source.supported:
            return None

    if pipeline is None:
        pipeline = model._ensure_phonon_warmup().wait()
    if pipeline is None:
        return None
    speakers = []
    for req in requests:
        speaker = model._prepare_speaker(req.source, pipeline)
        # A true batch skips the prefill draw for the checkpoint default.
        if speaker.prefix and speaker.default_key is None:
            mx.random.normal((1, model.flow_lm.ldim))
        speakers.append(speaker)
        req.source = None
    return pipeline, sentences, speakers


def _normalize_inputs(model, texts, voices, ref_audios, temperature, kwargs):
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
    if any(not isinstance(t, str) or not t.strip() for t in texts):
        raise ValueError("Each prompt must be a nonempty string.")
    return [
        _Request(text, voice, ref, model._sampling_params(temp, **kwargs))
        for text, voice, ref, temp in zip(texts, voices, ref_audios, temperatures)
    ]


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
    requests = _normalize_inputs(model, texts, voices, ref_audios, temperature, kwargs)
    if not requests:
        return
    start = time.perf_counter()
    rate = model.sample_rate
    token_counts = [len(req.text.split()) for req in requests]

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

    batch = _prepare_batch(model, requests, frames_after_eos, verbose, kwargs)
    if batch is None:
        for i, req in enumerate(requests):
            for part in model._generate_request(
                req, stream, streaming_interval, frames_after_eos, verbose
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

        return

    pipeline, sentences, speakers = batch
    buffers = [
        _AudioChunkBuffer(rate, streaming_interval if stream else None)
        for _ in requests
    ]
    for j in range(max(map(len, sentences))):
        indices = [i for i, parts in enumerate(sentences) if j < len(parts)]
        rows = [
            (sentences[i][j], speakers[i].embedding, speakers[i].prefix)
            for i in indices
        ]
        # A later sentence can have fewer active rows in a different layout.
        active_sampling = [requests[i].sampling for i in indices]
        for offset, pcm, stops in _packets(model, pipeline, rows, active_sampling):
            for row, i in enumerate(indices):
                buf = buffers[i]
                if buf is None:
                    continue
                count = min(pcm.shape[1], stops[row] - offset)
                if count > 0:
                    audio = pcm[row, :count].reshape(-1)
                    if not stream:
                        buf.push(audio)
                        continue
                    for frame in mx.split(audio, count):
                        chunk = buf.push(frame)
                        if chunk is not None:
                            yield result(i, chunk, False)
                # EOS may fall at the very first position of a new block.
                # Deliver each final marker once, even for an empty tail.
                if (
                    stream
                    and stops[row] <= offset + pcm.shape[1]
                    and j + 1 == len(sentences[i])
                ):
                    buffers[i] = None
                    yield result(i, buf.flush(), True)
    if not stream:
        for i, buf in enumerate(buffers):
            yield result(i, buf.flush(), True)
