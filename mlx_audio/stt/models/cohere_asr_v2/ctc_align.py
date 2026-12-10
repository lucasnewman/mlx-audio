# SPDX-License-Identifier: Apache-2.0
#
# numpy re-implementation of the two CTC primitives the official Cohere ASR v2
# alignment pipeline takes from `torchaudio.functional` (`forced_align` and
# `merge_tokens`, see transformers `models/cohere_asr_v2/processing_cohere_asr_v2.py`).
#
# Why a re-implementation: this port runs on MLX / Apple Silicon and deliberately
# carries no torch/torchaudio dependency; the alignment math is plain DP over log
# probabilities and belongs in numpy. Semantics follow the official pipeline so that
# word timestamps match the reference implementation frame for frame:
#
#   * forced alignment: monotonic CTC path over the target label sequence;
#     labels may repeat across frames to extend one token, while repeated target
#     labels require an intervening blank. It maximizes summed log-probability and
#     returns the label emitted on every frame plus that frame's log-probability.
#   * merge_tokens: collapses each maximal run of equal non-blank frames into one
#     `(start, end)` span (end exclusive), exactly what the reference feeds to
#     `_time_words` as per-word label spans.
#
# The DP is O(T * U) with the label axis vectorized; a 35 s chunk (~3500 head
# frames, few hundred labels) runs in milliseconds.

from __future__ import annotations

import numpy as np

def ctc_forced_align(
    log_probs: np.ndarray,
    targets: np.ndarray,
    blank: int,
    require_complete: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Align `targets` (no blank) monotonically over the frames of `log_probs`.

    Args:
        log_probs: `(T, V)` log-probabilities per frame, column `blank` the CTC blank.
        targets: `(U,)` label ids to align, blank excluded.
        blank: the blank class id.

    Returns:
        `(frame_labels, frame_scores)`: the class id emitted on each of the `T`
        frames (blank where nothing is emitted) and the log-probability of that
        emission on the optimal path. Mirrors `torchaudio.functional.forced_align`.
    """
    log_probs = np.asarray(log_probs, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.int64)
    t_count, vocab = log_probs.shape
    u_count = len(targets)
    if t_count == 0 or u_count == 0:
        return np.full(t_count, blank, dtype=np.int64), np.zeros(t_count)

    states = np.full(2 * u_count + 1, blank, dtype=np.int64)
    states[1::2] = targets
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    state_ids = np.arange(len(states), dtype=np.int32)
    backpointers = np.full((t_count, len(states)), -1, dtype=np.int32)
    previous = np.full(len(states), -np.inf)
    previous[0] = log_probs[0, blank]
    previous[1] = log_probs[0, targets[0]]

    for frame in range(1, t_count):
        stay = previous
        advance = np.concatenate(([-np.inf], previous[:-1]))
        skip_ahead = np.concatenate(([-np.inf, -np.inf], previous[:-2]))
        skip_ahead = np.where(skip, skip_ahead, -np.inf)
        transitions = np.stack((stay, advance, skip_ahead))
        best_transition = np.argmax(transitions, axis=0)
        backpointers[frame] = state_ids - best_transition
        previous = np.max(transitions, axis=0) + log_probs[frame, states]

    final_states = np.array([len(states) - 1, len(states) - 2])
    if require_complete:
        best_state = int(final_states[np.argmax(previous[final_states])])
        if not np.isfinite(previous[best_state]):
            raise ValueError("Not enough valid frames for complete CTC alignment")
    else:
        best_state = int(np.argmax(previous))
    frame_labels = np.empty(t_count, dtype=np.int64)
    frame_scores = np.empty(t_count, dtype=np.float64)
    state = best_state
    for t in range(t_count - 1, -1, -1):
        frame_labels[t] = states[state]
        frame_scores[t] = log_probs[t, frame_labels[t]]
        if t:
            state = int(backpointers[t, state])
    return frame_labels, frame_scores


def merge_tokens(
    frame_labels: np.ndarray, frame_scores: np.ndarray, blank: int
) -> list[tuple[int, int]]:
    """Collapse each maximal run of equal non-blank frames into `(start, end)` (end exclusive).

    Mirrors `torchaudio.functional.merge_tokens`: blank runs disappear, repeated
    labels stay separate runs when a blank separates them (adjacent repeated frames
    extend one span), and the spans feed the word-span builder.
    """
    frame_labels = np.asarray(frame_labels)
    spans: list[tuple[int, int]] = []
    start = None
    for index, label in enumerate(frame_labels):
        if label == blank:
            start = None
            continue
        if start is None or frame_labels[index - 1] != label:
            start = index
        end = index + 1
        if index + 1 == len(frame_labels) or frame_labels[index + 1] != label:
            spans.append((start, end))
    return spans
