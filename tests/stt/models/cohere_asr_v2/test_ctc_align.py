# SPDX-License-Identifier: Apache-2.0
"""numpy CTC primitives against hand-built optimal paths.

Runs under pytest or straight python (the dev venv may lack pytest):
    python tests/stt/models/cohere_asr_v2/test_ctc_align.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from mlx_audio.stt.models.cohere_asr_v2.ctc_align import ctc_forced_align, merge_tokens

BLANK = 3
VOCAB = 4


def _lp(chosen_per_frame: list[int], sharp: float = 8.0) -> np.ndarray:
    """log-probs where `chosen_per_frame[t]` gets high probability, others low."""
    out = np.full((len(chosen_per_frame), VOCAB), -sharp)
    for t, c in enumerate(chosen_per_frame):
        out[t, c] = 0.0
    return out


def test_optimal_path_matches_chosen_emissions():
    path = [BLANK, 0, BLANK, 1, BLANK, 2, BLANK]
    labels, scores = ctc_forced_align(_lp(path), np.array([0, 1, 2]), BLANK)
    assert list(labels) == path
    assert np.allclose(scores, 0.0)


def test_repeated_label_requires_blank_between():
    # Two adjacent targets with the same class require a blank between them.
    labels, _ = ctc_forced_align(
        _lp([0, 0, 0]), np.array([0, 0]), BLANK, require_complete=True
    )
    assert list(labels) == [0, BLANK, 0]


def test_repeated_frames_extend_one_target_span():
    path = [0, 0, 0]
    labels, _ = ctc_forced_align(_lp(path), np.array([0]), BLANK)
    assert list(labels) == path
    assert merge_tokens(labels, np.zeros(len(labels)), BLANK) == [(0, 3)]


def test_extra_frames_stay_blank_at_edges():
    path = [BLANK, BLANK, 1, BLANK, BLANK]
    labels, _ = ctc_forced_align(_lp(path), np.array([1]), BLANK)
    assert list(labels) == path


def test_different_labels_may_abut():
    # standard CTC allows two different labels on consecutive frames
    path = [BLANK, 1, 2]
    labels, _ = ctc_forced_align(_lp(path), np.array([1, 2]), BLANK)
    assert list(labels) == path
    labels, _ = ctc_forced_align(_lp([0, 1]), np.array([0, 1]), BLANK)
    assert list(labels) == [0, 1]


def test_sufficient_frames_force_all_labels_even_when_low_probability():
    logits = _lp([0, 0])
    labels, _ = ctc_forced_align(
        logits, np.array([0, 1]), BLANK, require_complete=True
    )
    assert list(labels) == [0, 1]


def test_repeated_label_with_blank_padding():
    path = [BLANK, 0, BLANK, 0, BLANK]
    labels, _ = ctc_forced_align(_lp(path), np.array([0, 0]), BLANK)
    assert list(labels) == path


def test_merge_tokens_collapses_runs_and_drops_blank():
    labels = np.array([BLANK, 0, 0, BLANK, 1, 1, 1, BLANK, 0])
    spans = merge_tokens(labels, np.zeros(len(labels)), BLANK)
    assert spans == [(1, 3), (4, 7), (8, 9)]


def test_ctc_collapse_of_random_alignment_matches_targets():
    rng = np.random.default_rng(7)
    targets = np.array([0, 2, 1])
    labels, _ = ctc_forced_align(
        rng.normal(0, 2, size=(40, VOCAB)), targets, BLANK, require_complete=True
    )
    collapsed = []
    previous = BLANK
    for label in labels:
        if label != BLANK and label != previous:
            collapsed.append(int(label))
        previous = int(label)
    assert collapsed == targets.tolist()


if __name__ == "__main__":
    import inspect
    import sys

    fns = [f for n, f in sorted(globals().items()) if n.startswith("test_") and inspect.isfunction(f)]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(len(fns), "tests passed")
    sys.exit(0)
