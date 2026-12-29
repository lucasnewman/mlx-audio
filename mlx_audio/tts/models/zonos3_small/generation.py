# Adapted from Zyphra's ZONOS3-Small inference engine (Apache-2.0):
# https://github.com/Zyphra/ZONOS3-Small
"""Audio spans in the codebook delay pattern, and sampling."""

from __future__ import annotations

import math
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from ..zonos3.generation import sample_row
from .config import AUDIO_PAD, CODEBOOK_SIZE, EOA, FRAME_RATE, N_CODEBOOKS

_AUDIO_IDS = SimpleNamespace(
    audio_pad_id=AUDIO_PAD,
    codebook_size=CODEBOOK_SIZE,
    eoa_id=EOA,
    n_codebooks=N_CODEBOOKS,
)


def frame_budget(text: str) -> int:
    """Default frame limit of a span speaking ``text`` (at most 600 s)."""
    return min(600 * FRAME_RATE, math.ceil(FRAME_RATE * (5 + 0.3 * len(text))))


class AudioSpan:
    """One generated span; row ``j`` holds codebook ``c`` of frame ``j - c``.

    Rows are fed back exactly as sampled. The first row holding an end-of-audio id
    ends the audio at frame ``j - c`` for its highest such codebook ``c``; the span
    is complete once that many frames have all ten codebooks.
    """

    def __init__(self, max_frames: int):
        if max_frames < 1:
            raise ValueError("the frame limit must be positive")
        self.max_frames = max_frames
        self.rows: list[list[int]] = []
        self.end: int | None = None
        self.hit_limit = False
        self.emitted = 0

    @property
    def complete(self) -> bool:
        return self.end is not None and len(self.rows) >= self.end + N_CODEBOOKS

    def sample(self, logits: mx.array, history: list[list[int]], key, **sampling):
        """Sample the next row ``[10]`` from softcapped ``logits [10, vocab]``."""
        step = len(self.rows)
        row = sample_row(
            logits,
            _AUDIO_IDS,
            step=step,
            history=history,
            min_frames=1,  # EOA from frame 1 on in every codebook
            has_audio_prefix=True,  # keep the ids sampled before a codebook starts
            key=key,
            **sampling,
        ).tolist()
        if self.end is None and step == self.max_frames:
            row[0] = EOA
        return row

    def push(self, row: list[int]) -> np.ndarray:
        """Record a row; returns the frames ``[n, 10]`` it completed."""
        step = len(self.rows)
        self.rows.append(row)
        if self.end is None and EOA in row:
            last = max(c for c, code in enumerate(row) if code == EOA)
            self.end = max(step - last, 0)
            self.hit_limit = step == self.max_frames and last == 0
        stop = len(self.rows) - N_CODEBOOKS + 1
        if self.end is not None:
            stop = min(stop, self.end)
        frames = [
            [min(self.rows[f + c][c], CODEBOOK_SIZE - 1) for c in range(N_CODEBOOKS)]
            for f in range(self.emitted, stop)
        ]
        self.emitted = max(self.emitted, stop)
        return np.array(frames, np.int32).reshape(-1, N_CODEBOOKS)


def sample_text(
    logits: mx.array, allowed: mx.array, key, temperature=0.0, top_k=0, top_p=1.0
) -> int:
    x = mx.where(allowed, logits, -mx.inf)
    if temperature <= 0:
        return mx.argmax(x).item()
    x = x / temperature
    order = mx.argsort(-x)
    if top_k > 0:
        order = order[:top_k]
    ranked = x[order]
    probs = mx.softmax(ranked)
    keep = mx.cumsum(probs) - probs <= top_p
    ranked = mx.where(keep, ranked, -mx.inf)
    return order[mx.random.categorical(ranked, key=key)].item()
