from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn

from mlx_audio.lm.sample_utils import apply_top_k as _apply_top_k_logprobs


def _mask_logits_from_logprobs(logits: mx.array, logprobs: mx.array) -> mx.array:
    return mx.where(logprobs == -mx.inf, -mx.inf, logits)


def apply_top_k(logits: mx.array, top_k: int | None) -> mx.array:
    if top_k is None or int(top_k) <= 0 or int(top_k) >= logits.shape[-1]:
        return logits
    logprobs = nn.log_softmax(logits, axis=-1)
    return _mask_logits_from_logprobs(
        logits, _apply_top_k_logprobs(logprobs, int(top_k))
    )


def apply_top_p(logits: mx.array, top_p: float | None) -> mx.array:
    if top_p is None or float(top_p) <= 0.0 or float(top_p) >= 1.0:
        return logits
    order = mx.argsort(-logits, axis=-1)
    sorted_logits = mx.take_along_axis(logits, order, axis=-1)
    probs = mx.softmax(sorted_logits.astype(mx.float32), axis=-1)
    keep = mx.cumsum(probs, axis=-1, inclusive=False) < float(top_p)
    keep = mx.put_along_axis(mx.zeros_like(keep), order, keep, axis=-1)
    return mx.where(keep, logits, -mx.inf)


def apply_repetition_penalty_delay_pattern(
    logits: mx.array,
    prev_tokens: mx.array | None,
    penalty: float,
) -> mx.array:
    if prev_tokens is None or float(penalty) == 1.0 or prev_tokens.size == 0:
        return logits

    if logits.ndim not in (2, 3):
        raise ValueError(f"Expected logits rank 2 or 3, got {logits.shape}")

    previous = prev_tokens
    if logits.ndim == 3 and previous.ndim > 1:
        previous = mx.swapaxes(previous, -1, -2)
    vocab_size = logits.shape[-1]
    sentinel = mx.array(vocab_size)
    valid = (previous >= 0) & (previous < sentinel)
    indices = mx.where(valid, previous, sentinel).astype(mx.int32)
    seen = mx.zeros((*indices.shape[:-1], vocab_size + 1), dtype=mx.bool_)
    seen = mx.put_along_axis(seen, indices, mx.array(True), axis=-1)[..., :-1]
    penalized = mx.where(logits > 0, logits / float(penalty), logits * float(penalty))
    return mx.where(seen, penalized, logits)


def sample_token(
    logits: mx.array,
    *,
    prev_tokens: mx.array | None = None,
    repetition_penalty: float = 1.0,
    top_p: float | None = None,
    top_k: int | None = None,
    do_sample: bool = True,
) -> mx.array:
    logits = apply_repetition_penalty_delay_pattern(
        logits, prev_tokens=prev_tokens, penalty=repetition_penalty
    )
    if not do_sample:
        return mx.argmax(logits, axis=-1).astype(mx.int32)

    original_shape = logits.shape
    vocab_size = int(original_shape[-1])
    logits = logits.reshape(-1, vocab_size)
    logits = apply_top_k(logits, top_k)
    logits = apply_top_p(logits, top_p)
    return (
        mx.random.categorical(logits, axis=-1)
        .reshape(original_shape[:-1])
        .astype(mx.int32)
    )
