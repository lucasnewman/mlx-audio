# Copyright © 2026 Neywa Labs Inc.
# Adapted from ACE-Music/ACE-Music-V1-Flash (Apache-2.0).

"""Flash's count-based repetition penalty and top-k then top-p sampling."""

import mlx.core as mx


def make_logits_processor(prompt_length, penalty, window):
    def process(tokens, logits):
        # Both the penalty and the sampling distribution are computed in FP32.
        logits = logits.astype(mx.float32)
        history = tokens[prompt_length:]
        if not window or not history.size or penalty == 1:
            return logits
        history = history[-window:]
        counts = (history[:, None] == history[None, :]).sum(axis=-1)
        multiplier = mx.power(mx.array(penalty), counts)
        index = mx.broadcast_to(history[None], (logits.shape[0], history.size))
        values = mx.take_along_axis(logits, index, axis=-1)
        values = mx.where(values < 0, values * multiplier, values / multiplier)
        return mx.put_along_axis(logits, index, values, axis=-1)

    return process


def truncate_probs(probs, top_p, top_k):
    """Keep exactly k candidates, then a nucleus; resolve boundary ties by token id."""
    size = probs.shape[-1]
    limited = 0 < top_k < size
    if top_p >= 1 and not limited:
        return probs
    top = mx.topk(probs, top_k, axis=-1) if limited else probs
    ordered = -mx.sort(-top, axis=-1)
    if top_p < 1:
        before = mx.cumsum(ordered, axis=-1) - ordered
        inside = before < top_p * ordered.sum(axis=-1, keepdims=True)
    else:
        inside = mx.ones(ordered.shape, dtype=mx.bool_)
    taken = inside.sum(axis=-1, keepdims=True)
    cutoff = mx.min(mx.where(inside, ordered, mx.inf), axis=-1, keepdims=True)
    budget = taken - (ordered > cutoff).sum(axis=-1, keepdims=True)
    mass = mx.where(inside, ordered, 0).sum(axis=-1, keepdims=True)
    tied = probs == cutoff
    rank = mx.cumsum(tied.astype(mx.float32), axis=-1)
    keep = (probs > cutoff) | (tied & (rank <= budget))
    return mx.where(keep, probs, 0) / mx.maximum(mass, 1e-12)


def make_sampler(temperature, top_k, top_p, *, seed):
    key = mx.random.key(seed % 2**32)

    def sample(logprobs):
        nonlocal key
        key, draw = mx.random.split(key)
        probs = mx.softmax(logprobs.astype(mx.float32) / temperature, axis=-1)
        probs = truncate_probs(probs, top_p, top_k)
        return mx.random.categorical(mx.log(probs), key=draw)

    return sample
