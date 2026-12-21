"""Static batches of independent Phonon utterances."""

import math
import time
from pathlib import Path

import mlx.core as mx

from mlx_audio.tts.models.base import BatchGenerationResult

from .conditioners import TokenizedText
from .pocket_tts import _MAX_PREFIX_FRAMES, _format_duration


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


def _packets(model, pipeline, rows, temperatures):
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
    for (s, voice, _), length in zip(rows, lengths):
        conditions.append(_condition(model, voice))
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


def _prepare_batch(model, texts, voices, ref_audios, tail, verbose, kwargs):
    # A single row and per-request sampling overrides use generate().
    if (
        len(texts) == 1
        or not model._can_accelerate()
        or kwargs.get("noise_clamp") is not None
        or kwargs.get("lsd_decode_steps") not in (None, 1)
        or kwargs.get("eos_threshold") is not None
    ):
        return None
    model._validate_sampling()
    pipeline = model._ensure_phonon_warmup().wait()
    if pipeline is None:
        return None
    sentences = [list(model._sentences(text, tail)) for text in texts]
    if any(not s.supported for parts in sentences for s in parts):
        return None
    speakers = [
        _speaker(model, pipeline, v, r, verbose) for v, r in zip(voices, ref_audios)
    ]
    if any(
        prefix and prefix[0][0].shape[2] > _MAX_PREFIX_FRAMES for _, prefix in speakers
    ):
        return None
    return pipeline, sentences, speakers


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

    batch = _prepare_batch(
        model, texts, voices, ref_audios, frames_after_eos, verbose, kwargs
    )
    if batch is None:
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

        return

    pipeline, sentences, speakers = batch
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
