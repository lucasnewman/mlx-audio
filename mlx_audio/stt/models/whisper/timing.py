# Copyright © 2023 Apple Inc.
# -*- coding: utf-8 -*-

import itertools
from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import mlx.core as mx
import numpy as np

from .audio import HOP_LENGTH, SAMPLE_RATE, TOKENS_PER_SECOND

if TYPE_CHECKING:
    from .model import Whisper


def _flip_negative_bits(bits):
    # Map float32 sign-magnitude bits to ordered integers and back. This keeps
    # subnormals on Metal and maps both zeros to positive zero like np.median.
    return mx.where(bits < 0, -(bits & 0x7FFFFFFF), bits)


def _median7(*values):
    # Seven odd-even transposition passes sort each window in parallel.
    values = list(values)
    for phase in range(7):
        for i in range(phase % 2, 6, 2):
            a, b = values[i], values[i + 1]
            values[i], values[i + 1] = mx.minimum(a, b), mx.maximum(a, b)
    # NaNs sort outside the two infinities. Propagate either sign.
    median = mx.where(values[6] > 0x7F800000, values[6], values[3])
    return mx.where(values[0] < -0x7F800000, values[0], median)


def median_filter(x: mx.array, filter_width: int) -> mx.array:
    """Apply a median filter of width `filter_width` along the last dimension of `x`"""
    pad_width = filter_width // 2
    if x.shape[-1] <= pad_width:
        return x

    if filter_width == 7 and x.ndim == 3:
        x = mx.stop_gradient(x)  # The NumPy path detaches the weights.
        padded = mx.concatenate([x[..., 3:0:-1], x, x[..., -2:-5:-1]], axis=-1)
        keys = _flip_negative_bits(padded.astype(mx.float32).view(mx.int32))
        median = _median7(*(keys[..., i : i + x.shape[-1]] for i in range(7)))
        return _flip_negative_bits(median).view(mx.float32)

    if (ndim := x.ndim) <= 2:
        x = x[None, None, :]

    assert (
        filter_width > 0 and filter_width % 2 == 1
    ), "`filter_width` should be an odd number"

    # Reflect-pad along the last dimension using numpy (MLX lacks reflect pad)
    x_np = np.pad(
        np.array(x),
        ((0, 0), (0, 0), (pad_width, pad_width)),
        mode="reflect",
    )

    # Sliding window median using numpy (no scipy dependency)
    windows = np.lib.stride_tricks.sliding_window_view(
        x_np.astype(np.float32), filter_width, axis=-1
    )
    result = np.median(windows, axis=-1)

    if ndim <= 2:
        result = result[0, 0]

    return mx.array(result)


def _backtrace(trace: np.ndarray):
    i = trace.shape[0] - 1
    j = trace.shape[1] - 1
    trace[0, :] = 2
    trace[:, 0] = 1

    result = []
    while i > 0 or j > 0:
        result.append((i - 1, j - 1))

        if trace[i, j] == 0:
            i -= 1
            j -= 1
        elif trace[i, j] == 1:
            i -= 1
        elif trace[i, j] == 2:
            j -= 1
        else:
            raise ValueError("Unexpected trace[i, j]")

    result = np.array(result)
    return result[::-1, :].T


def dtw(x: np.ndarray) -> np.ndarray:
    """Dynamic Time Warping using numpy.

    Cell (i, j) depends only on cells of the two previous anti-diagonals
    (i + j - 1 and i + j - 2), so each anti-diagonal is computed at once.
    The tables are stored skewed, with row k holding the anti-diagonal
    i + j == k indexed by i, so every step reads contiguous slices.
    """
    N, M = x.shape
    num_diagonals = N + M + 1
    cost = np.full((num_diagonals, N + 1), np.inf, dtype=np.float32)
    trace = np.full((num_diagonals, N + 1), -1.0, dtype=np.float32)
    cost[0, 0] = 0

    rows = np.arange(N + 1)[:, None]
    cols = np.arange(M + 1)[None, :]
    skewed_x = np.zeros((num_diagonals, N + 1), dtype=x.dtype)
    skewed_x[rows[1:] + cols[:, 1:], rows[1:]] = x

    for k in range(2, num_diagonals):
        first_row, end_row = max(1, k - M), min(N, k - 1) + 1
        diagonal_cost = cost[k - 2, first_row - 1 : end_row - 1]
        up_cost = cost[k - 1, first_row - 1 : end_row - 1]
        left_cost = cost[k - 1, first_row:end_row]

        take_diagonal = (diagonal_cost < up_cost) & (diagonal_cost < left_cost)
        take_up = (up_cost < diagonal_cost) & (up_cost < left_cost)
        best = np.where(
            take_diagonal, diagonal_cost, np.where(take_up, up_cost, left_cost)
        )
        cost[k, first_row:end_row] = skewed_x[k, first_row:end_row] + best
        trace[k, first_row:end_row] = np.where(
            take_diagonal, 0, np.where(take_up, 1, 2)
        )

    return _backtrace(trace[rows + cols, rows])


@dataclass
class WordTiming:
    word: str
    tokens: List[int]
    start: float
    end: float
    probability: float


def find_alignment(
    model: "Whisper",
    tokenizer,
    text_tokens: List[int],
    mel: mx.array,
    num_frames: int,
    *,
    medfilt_width: int = 7,
    qk_scale: float = 1.0,
    audio_features: mx.array | None = None,
) -> List[WordTiming]:
    if len(text_tokens) == 0:
        return []

    tokens = mx.array(
        [
            *tokenizer.sot_sequence,
            tokenizer.no_timestamps,
            *text_tokens,
            tokenizer.eot,
        ]
    )

    logits, cross_qk = model.forward_with_cross_qk(
        mel[None, :],
        tokens[None, :],
        audio_features=audio_features[None, :] if audio_features is not None else None,
    )
    # consider only the logits associated with predicting text
    sampled_logits = logits[0][len(tokenizer.sot_sequence) : -2, : tokenizer.eot]
    token_probs = mx.softmax(sampled_logits, precise=True, axis=-1)
    text_token_probs = mx.take_along_axis(
        token_probs, mx.array(text_tokens)[:, None], axis=1
    ).squeeze(1)
    text_token_probs = np.array(text_token_probs)

    # heads * tokens * frames
    alignment_heads = model.alignment_heads.tolist()
    weights = mx.stack([cross_qk[_l][0, _h] for _l, _h in alignment_heads])
    weights = weights[:, :, : num_frames // 2]
    weights = mx.softmax(weights * qk_scale, axis=-1, precise=True)
    weights = weights.astype(mx.float32)
    mean = mx.mean(weights, axis=-2, keepdims=True)
    std = mx.var(weights, axis=-2, keepdims=True, ddof=0).sqrt()
    weights = (weights - mean) / std
    weights = median_filter(weights, medfilt_width)

    matrix = np.array(mx.mean(weights, axis=0))
    matrix = matrix[len(tokenizer.sot_sequence) : -1]
    text_indices, time_indices = dtw(-matrix)

    words, word_tokens = tokenizer.split_to_word_tokens(text_tokens + [tokenizer.eot])
    if len(word_tokens) <= 1:
        # return on eot only
        # >>> np.pad([], (1, 0))
        # array([0.])
        # This results in crashes when we lookup jump_times with float, like
        # IndexError: arrays used as indices must be of integer (or boolean) type
        return []
    word_boundaries = np.pad(np.cumsum([len(t) for t in word_tokens[:-1]]), (1, 0))

    jumps = np.pad(np.diff(text_indices), (1, 0), constant_values=1).astype(bool)
    jump_times = time_indices[jumps] / TOKENS_PER_SECOND
    start_times = jump_times[word_boundaries[:-1]]
    end_times = jump_times[word_boundaries[1:]]
    word_probabilities = [
        np.mean(text_token_probs[i:j])
        for i, j in zip(word_boundaries[:-1], word_boundaries[1:])
    ]

    return [
        WordTiming(word, tokens, start, end, probability)
        for word, tokens, start, end, probability in zip(
            words, word_tokens, start_times, end_times, word_probabilities
        )
    ]


def merge_punctuations(alignment: List[WordTiming], prepended: str, appended: str):
    # merge prepended punctuations
    i = len(alignment) - 2
    j = len(alignment) - 1
    while i >= 0:
        previous = alignment[i]
        following = alignment[j]
        if previous.word.startswith(" ") and previous.word.strip() in prepended:
            # prepend it to the following word
            following.word = previous.word + following.word
            following.tokens = previous.tokens + following.tokens
            previous.word = ""
            previous.tokens = []
        else:
            j = i
        i -= 1

    # merge appended punctuations
    i = 0
    j = 1
    while j < len(alignment):
        previous = alignment[i]
        following = alignment[j]
        if not previous.word.endswith(" ") and following.word in appended:
            # append it to the previous word
            previous.word = previous.word + following.word
            previous.tokens = previous.tokens + following.tokens
            following.word = ""
            following.tokens = []
        else:
            i = j
        j += 1


def add_word_timestamps(
    *,
    segments: List[dict],
    model: "Whisper",
    tokenizer,
    mel: mx.array,
    num_frames: int,
    prepend_punctuations: str = "\"'\u201c\u00bf([{-",
    append_punctuations: str = "\"'.\u3002,\uff0c!\uff01?\uff1f:\uff1a\u201d)]\u007d\u3001",
    last_speech_timestamp: float,
    **kwargs,
):
    if len(segments) == 0:
        return

    text_tokens_per_segment = [
        [token for token in segment["tokens"] if token < tokenizer.eot]
        for segment in segments
    ]

    text_tokens = list(itertools.chain.from_iterable(text_tokens_per_segment))
    alignment = find_alignment(model, tokenizer, text_tokens, mel, num_frames, **kwargs)
    word_durations = np.array([t.end - t.start for t in alignment])
    word_durations = word_durations[word_durations.nonzero()]
    median_duration = np.median(word_durations) if len(word_durations) > 0 else 0.0
    median_duration = min(0.7, float(median_duration))
    max_duration = median_duration * 2

    # hack: truncate long words at sentence boundaries.
    # a better segmentation algorithm based on VAD should be able to replace this.
    if len(word_durations) > 0:
        sentence_end_marks = ".。!！?？"
        # ensure words at sentence boundaries are not longer than twice the median word duration.
        for i in range(1, len(alignment)):
            if alignment[i].end - alignment[i].start > max_duration:
                if alignment[i].word in sentence_end_marks:
                    alignment[i].end = alignment[i].start + max_duration
                elif alignment[i - 1].word in sentence_end_marks:
                    alignment[i].start = alignment[i].end - max_duration

    merge_punctuations(alignment, prepend_punctuations, append_punctuations)

    time_offset = segments[0]["seek"] * HOP_LENGTH / SAMPLE_RATE
    word_index = 0

    for segment, text_tokens in zip(segments, text_tokens_per_segment):
        saved_tokens = 0
        words = []

        while word_index < len(alignment) and saved_tokens < len(text_tokens):
            timing = alignment[word_index]

            if timing.word:
                words.append(
                    dict(
                        word=timing.word,
                        start=float(round(time_offset + timing.start, 2)),
                        end=float(round(time_offset + timing.end, 2)),
                        probability=float(timing.probability),
                    )
                )

            saved_tokens += len(timing.tokens)
            word_index += 1

        # hack: truncate long words at segment boundaries.
        # a better segmentation algorithm based on VAD should be able to replace this.
        if len(words) > 0:
            # ensure the first and second word after a pause is not longer than
            # twice the median word duration.
            if words[0]["end"] - last_speech_timestamp > median_duration * 4 and (
                words[0]["end"] - words[0]["start"] > max_duration
                or (
                    len(words) > 1
                    and words[1]["end"] - words[0]["start"] > max_duration * 2
                )
            ):
                if (
                    len(words) > 1
                    and words[1]["end"] - words[1]["start"] > max_duration
                ):
                    boundary = max(words[1]["end"] / 2, words[1]["end"] - max_duration)
                    words[0]["end"] = words[1]["start"] = boundary
                words[0]["start"] = max(0, words[0]["end"] - max_duration)

            # prefer the segment-level start timestamp if the first word is too long.
            if (
                segment["start"] < words[0]["end"]
                and segment["start"] - 0.5 > words[0]["start"]
            ):
                words[0]["start"] = max(
                    0, min(words[0]["end"] - median_duration, segment["start"])
                )
            else:
                segment["start"] = words[0]["start"]

            # prefer the segment-level end timestamp if the last word is too long.
            if (
                segment["end"] > words[-1]["start"]
                and segment["end"] + 0.5 < words[-1]["end"]
            ):
                words[-1]["end"] = max(
                    words[-1]["start"] + median_duration, segment["end"]
                )
            else:
                segment["end"] = words[-1]["end"]

            last_speech_timestamp = segment["end"]

        segment["words"] = words
