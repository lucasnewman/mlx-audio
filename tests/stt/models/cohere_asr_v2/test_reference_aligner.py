# SPDX-License-Identifier: Apache-2.0
"""ReferenceAligner cross-chunk alignment on synthetic logits."""

import os
import sys
import unicodedata
from unittest.mock import patch

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")))

from mlx_audio.stt.models.cohere_asr_v2.alignment import (
    ReferenceAligner,
    _detect_quiet_spans,
)

WORDS = ["hello", "world"]
# WordAligner vocab: unknown, normalized unknown piece, hello, world, then blank.
V = 5
BLANK = V - 1
ALIGNMENT_BLANK = 9
HELLO, WORLD = 2, 3


class FakeTok:
    def get_vocab_size(self):
        return V - 1

    def id_to_token(self, i):
        names = ["<unk>"] + WORDS
        return names[i] if i < len(names) else "<unk>"

    def to_str(self):
        import json
        return json.dumps({"added_tokens": []})

    def encode(self, text, add_special_tokens=False):
        class R:
            tokens = (
                list(text)
                if text and all(ord(char) > 0x3000 for char in text)
                else text.split()
            )
        return R()

    @property
    def normalizer(self):
        class Normalizer:
            def normalize_str(self, text):
                return unicodedata.normalize("NFKC", text).lower()

        return Normalizer()

    def decode(self, ids, skip_special_tokens=True):
        inv = {v: k for k, v in self._vocab().items()}
        return " ".join(inv.get(i, "<unk>") for i in ids)

    def token_to_id(self, p):
        return self._vocab().get(p, 0)

    def _vocab(self):
        return {"<unk>": 0, "hello": 1, "world": 2}


class FakeAlignmentTok:
    def token_to_id(self, token):
        return 9 if token == "▁" else None

    def encode(self, text, add_special_tokens=False):
        class Result:
            ids = {"hello": [8, 9], "world": [3]}.get(text, [7])

        return Result()


def _ctc_chunk(path):
    out = np.full((len(path), V), -8.0, dtype=np.float32)
    for t, c in enumerate(path):
        out[t, c] = 0.0
    return out


def test_two_chunks_silence_separated():
    # chunk0: blank, hello, blank | chunk1: blank, world, blank
    chunks = [
        {"ctc": _ctc_chunk([BLANK, HELLO, BLANK]), "boundary": _boundary(),
         "length": 24, "offset": 0.0, "text": "hello"},
        {"ctc": _ctc_chunk([BLANK, WORLD, BLANK]), "boundary": _boundary(),
         "length": 24, "offset": 0.24, "text": "world"},
    ]
    ra = ReferenceAligner(FakeTok())
    timed, unaligned, error = ra.align_across("hello world", "en", chunks)
    assert error is None, error
    assert not unaligned, unaligned
    assert [w for w, _, _ in timed] == ["hello", "world"]
    (w0, s0, e0), (w1, s1, e1) = timed
    assert abs(s0 - 0.08) < 1e-6 and abs(e0 - 0.16) < 1e-6, (s0, e0)
    assert abs(s1 - 0.32) < 1e-6 and abs(e1 - 0.40) < 1e-6, (s1, e1)


def _boundary():
    b = np.zeros((24, 2), dtype=np.float32)
    return b


def test_boundary_scores_drive_refinement():
    # boundary head: start scores at frame 8/32, end scores at 16/40 (global frames)
    chunks = [
        {"ctc": _ctc_chunk([BLANK, HELLO, BLANK]),
         "boundary": _boundary_with([(8, 0), (16, 1)]), "length": 24, "offset": 0.0, "text": "hello"},
        {"ctc": _ctc_chunk([BLANK, WORLD, BLANK]),
         "boundary": _boundary_with([(8, 0), (16, 1)]), "length": 24, "offset": 0.24, "text": "world"},
    ]
    ra = ReferenceAligner(FakeTok())
    timed, unaligned, error = ra.align_across("hello world", "en", chunks)
    assert error is None, error
    (w0, s0, e0), (w1, s1, e1) = timed
    assert abs(s0 - 0.08) < 1e-6 and abs(e0 - 0.16) < 1e-6
    assert abs(s1 - 0.32) < 1e-6 and abs(e1 - 0.40) < 1e-6


def test_single_head_frame_ctc_anchor_expands_boundary_window_only():
    aligner = ReferenceAligner(FakeTok())
    boundary = np.full((160, 2), -20.0, dtype=np.float32)
    boundary[24, 0] = 20.0
    boundary[72, 1] = 20.0

    short_anchor, _ = aligner._time_words(
        [("hello", [HELLO])], [(80, 88)], boundary, len(boundary)
    )
    longer_anchor, _ = aligner._time_words(
        [("hello", [HELLO])], [(80, 96)], boundary, len(boundary)
    )

    assert short_anchor == [(0.24, 0.72)]
    assert longer_anchor[0][0] >= 0.32


def _boundary_with(pairs):
    b = np.zeros((24, 2), dtype=np.float32)
    for frame, col in pairs:
        b[frame, col] = 20.0
        b[frame, 1 - col] = -20.0
    return b


def test_text_running_past_audio_is_unaligned_not_fatal():
    # A single row must not keep a partial CTC path when the full text cannot fit.
    chunks = [
        {"ctc": _ctc_chunk([HELLO]), "boundary": np.zeros((8, 2), np.float32),
         "length": 8, "offset": 0.0, "text": "hello"},
    ]
    ra = ReferenceAligner(FakeTok())
    timed, unaligned, error = ra.align_across("hello hello hello", "en", chunks)
    assert timed == []
    assert unaligned == [
        {"text": "hello", "index": 0},
        {"text": "hello", "index": 1},
        {"text": "hello", "index": 2},
    ]
    assert error and "frames are too few" in error


def test_alignment_targets_use_original_alignment_token_ids_and_filter_blank():
    aligner = ReferenceAligner(FakeTok(), alignment_tokenizer=FakeAlignmentTok())
    words, labels, repeats = aligner._alignment_targets("hello world", "en")
    assert words == [("hello", [8]), ("world", [3])]
    assert labels == [8, 3]
    assert repeats == 0
    assert aligner.blank == 9


def test_ctc_alignment_indexes_original_alignment_vocab_columns():
    logits = np.full((5, 10), -8.0, dtype=np.float32)
    logits[np.arange(5), [9, 8, 9, 3, 9]] = 0.0
    chunk = {
        "ctc": logits,
        "boundary": np.zeros((40, 2), dtype=np.float32),
        "length": 40,
        "offset": 0.0,
        "text": "hello world",
    }
    timed, unaligned, error = ReferenceAligner(
        FakeTok(), min_duration=0, alignment_tokenizer=FakeAlignmentTok()
    ).align_across("hello world", "en", [chunk])
    assert [word for word, _, _ in timed] == ["hello", "world"]
    assert not unaligned and error is None


def test_chunk_window_retries_until_cut_has_blank_on_both_sides():
    chunks = [
        {"ctc": _ctc_chunk([BLANK, BLANK]), "boundary": _boundary(),
         "length": 16, "offset": index * 0.16, "text": ""}
        for index in range(4)
    ]
    seen_frames = []
    reduced_blank = 2
    paths = [
        np.array([reduced_blank, 0, 0, reduced_blank, 1, reduced_blank,
                  reduced_blank, reduced_blank]),
        np.array([reduced_blank, reduced_blank, reduced_blank, reduced_blank,
                  reduced_blank, 0, 1, reduced_blank]),
        np.array([reduced_blank, reduced_blank, reduced_blank, 0]),
        np.array([0, 1]),
    ]

    def fake_forced_align(log_probs, targets, blank_id, require_complete=False):
        seen_frames.append(len(log_probs))
        assert blank_id == reduced_blank
        path = paths[len(seen_frames) - 1]
        assert len(path) == len(log_probs)
        return path, np.zeros(len(path))

    aligner = ReferenceAligner(FakeTok())
    with patch(
        "mlx_audio.stt.models.cohere_asr_v2.alignment.ctc_forced_align",
        side_effect=fake_forced_align,
    ):
        spans = aligner._align_labels_across_chunks(
            [HELLO, WORLD], [2, 2, 2, 2], chunks
        )
    assert seen_frames == [8, 8, 4, 2]
    assert spans == [(6, 7), (7, 8)]


def test_zero_label_words_do_not_shift_the_rest():
    # punctuation-only words have no CTC labels: they are neither timed nor
    # unaligned, and must not shift the words after them
    chunks = [
        {"ctc": _ctc_chunk([BLANK, HELLO, BLANK]), "boundary": np.zeros((24, 2), np.float32),
         "length": 24, "offset": 0.0, "text": "hello"},
        {"ctc": _ctc_chunk([BLANK, WORLD, BLANK]), "boundary": np.zeros((24, 2), np.float32),
         "length": 24, "offset": 0.24, "text": "world"},
    ]
    ra = ReferenceAligner(FakeTok())
    timed, unaligned, error = ra.align_across("hello — world", "en", chunks)
    assert [w for w, _, _ in timed] == ["hello", "world"], timed
    assert not unaligned


def test_empty_transcript_is_not_fatal():
    chunks = [
        {"ctc": _ctc_chunk([BLANK, BLANK]), "boundary": np.zeros((16, 2), np.float32),
         "length": 16, "offset": 0.0, "text": ""},
    ]
    ra = ReferenceAligner(FakeTok())
    timed, unaligned, error = ra.align_across("— …", "en", chunks)
    assert timed == [] and not unaligned and error is None


def test_fast_speech_splits_head_frames():
    chunks = [
        {"ctc": _ctc_chunk([HELLO]), "boundary": np.zeros((8, 2), np.float32),
         "length": 8, "offset": 0.0, "text": "hello world"},
    ]
    timed, unaligned, error = ReferenceAligner(FakeTok(), min_duration=0).align_across(
        "hello world", "en", chunks
    )
    assert [word for word, _, _ in timed] == ["hello", "world"]
    assert not unaligned and error is None


def test_metaspace_word_split_preserves_surface_punctuation():
    aligner = ReferenceAligner(FakeTok())
    assert aligner._split_words("Ｈｅｌｌｏ, WORLD!", no_space=False) == [
        "hello,",
        "world!",
    ]


def test_zh_ja_pieces_and_auto_language_semantics():
    class PieceTok(FakeTok):
        def decode(self, ids, skip_special_tokens=False):
            return self._last_pieces[ids[0]]

        def encode(self, text, add_special_tokens=False):
            self._last_pieces = list(text)
            return type(
                "Encoded",
                (),
                {"tokens": self._last_pieces, "ids": list(range(len(self._last_pieces)))},
            )()

    aligner = ReferenceAligner(PieceTok())
    assert aligner._split_words("你好", no_space=True) == ["你", "好"]
    assert aligner._split_words("日本語", no_space=True) == ["日", "本", "語"]
    assert aligner._alignment_targets("你好", "auto")[0][0][0] == "你好"
    assert [word for word, _ in aligner._alignment_targets("你好", None)[0]] == ["你", "好"]


def test_no_space_word_split_decodes_byte_fallback_like_reference():
    class ByteFallbackTok(FakeTok):
        pieces = ["▁", "<0xF0>", "<0x9F>", "<0x98>", "<0x80>", "测", "试"]
        decoded = ["", "�", "�", "�", "�", "测", "试"]

        def encode(self, text, add_special_tokens=False):
            return type(
                "Encoded",
                (),
                {"tokens": self.pieces, "ids": list(range(len(self.pieces)))},
            )()

        def decode(self, ids, skip_special_tokens=False):
            return self.decoded[ids[0]]

    aligner = ReferenceAligner(ByteFallbackTok())
    assert aligner._split_words("😀测试", no_space=True) == [
        "",
        "�",
        "�",
        "�",
        "�",
        "测",
        "试",
    ]


def test_three_chunks_remap_frame_time_to_sample_offsets():
    chunks = [
        {"ctc": _ctc_chunk([BLANK, HELLO, BLANK]), "boundary": _boundary(),
         "length": 24, "offset": 0.0, "text": "hello"},
        {"ctc": _ctc_chunk([BLANK, WORLD, BLANK]), "boundary": _boundary(),
         "length": 24, "offset": 0.245, "text": "world"},
        {"ctc": _ctc_chunk([BLANK, BLANK, BLANK]), "boundary": _boundary(),
         "length": 24, "offset": 0.49, "text": ""},
    ]
    timed, unaligned, error = ReferenceAligner(FakeTok()).align_across(
        "hello world", "en", chunks
    )
    assert not unaligned and error is None
    assert abs(timed[1][1] - 0.325) < 1e-6
    assert abs(timed[1][2] - 0.405) < 1e-6


def test_chunk_time_uses_exact_chunk_sample_offset():
    chunks = [
        {"offset": 0.0},
        {"offset": 0.245},
        {"offset": 0.49},
    ]
    aligner = ReferenceAligner(FakeTok())
    assert abs(aligner._chunk_time(0.24, chunks, [24, 24, 24]) - 0.245) < 1e-6
    assert abs(aligner._chunk_time(0.32, chunks, [24, 24, 24]) - 0.325) < 1e-6


def test_infeasible_boundary_placement_keeps_ctc_times():
    chunks = [
        {"ctc": _ctc_chunk([BLANK, HELLO, BLANK]), "boundary": _boundary(),
         "length": 24, "offset": 0.0, "text": "hello"},
    ]
    aligner = ReferenceAligner(FakeTok(), window=0, min_duration=100)
    timed, unaligned, error = aligner.align_across("hello", "en", chunks)
    assert timed == [("hello", 0.08, 0.16)]
    assert not unaligned and error and "Infeasible" in error


def test_unaligned_indices_ignore_zero_label_words():
    chunks = [
        {"ctc": _ctc_chunk([HELLO]), "boundary": np.zeros((8, 2), np.float32),
         "length": 8, "offset": 0.0, "text": "hello"},
    ]
    timed, unaligned, _ = ReferenceAligner(FakeTok()).align_across(
        "hello — world hello", "en", chunks
    )
    assert timed == []
    assert unaligned == [
        {"text": "hello", "index": 0},
        {"text": "world", "index": 1},
        {"text": "hello", "index": 2},
    ]


def test_quiet_span_detection_finds_only_long_low_energy_regions():
    waveform = np.concatenate(
        [np.full(1000, 0.1), np.zeros(3000), np.full(1000, 0.1)]
    )
    assert _detect_quiet_spans(waveform, sample_rate=1000) == [(1.0, 4.0)]


def test_internal_silence_resegmentation_recovers_misplaced_words():
    alignment_tokenizer = FakeAlignmentTok()
    aligner = ReferenceAligner(FakeTok(), alignment_tokenizer=alignment_tokenizer)
    words, _, _ = aligner._alignment_targets("hello world hello world", "en")
    logits = np.full((59, 10), -20.0, dtype=np.float32)
    logits[:, ALIGNMENT_BLANK] = 0.0
    for frame, label in ((8, 8), (10, 3), (12, 8), (55, 3)):
        logits[frame, label] = 0.0
        logits[frame, ALIGNMENT_BLANK] = -20.0
    chunk = {
        "ctc": logits,
        "boundary": np.zeros((59 * 8, 2), dtype=np.float32),
        "length": 59 * 8,
        "offset": 0.0,
        "text": "hello world hello world",
        "silence_spans": [(1.04, 3.60)],
    }
    baseline = [
        ("hello", 0.64, 0.72),
        ("world", 0.80, 0.88),
        ("hello", 3.10, 3.18),
        ("world", 3.84, 3.92),
    ]
    refined = aligner._refine_internal_silences(
        words, baseline, [chunk], "en"
    )
    assert refined[0] == baseline[0]
    assert refined[1] == baseline[1]
    assert refined[2][1] < 1.04
    assert refined[3][1] > 3.60
    assert refined != baseline


def test_internal_silence_resegmentation_keeps_already_correct_cut():
    alignment_tokenizer = FakeAlignmentTok()
    aligner = ReferenceAligner(FakeTok(), alignment_tokenizer=alignment_tokenizer)
    words, _, _ = aligner._alignment_targets("hello world hello world", "en")
    logits = np.full((59, 10), -20.0, dtype=np.float32)
    logits[:, ALIGNMENT_BLANK] = 0.0
    for frame, label in ((8, 8), (10, 3), (12, 8), (55, 3)):
        logits[frame, label] = 0.0
        logits[frame, ALIGNMENT_BLANK] = -20.0
    chunk = {
        "ctc": logits,
        "boundary": np.zeros((59 * 8, 2), dtype=np.float32),
        "length": 59 * 8,
        "offset": 0.0,
        "text": "hello world hello world",
        "silence_spans": [(1.04, 3.60)],
    }
    baseline = [
        ("hello", 0.64, 0.72),
        ("world", 0.80, 0.88),
        ("hello", 0.96, 1.04),
        ("world", 4.40, 4.48),
    ]
    assert aligner._refine_internal_silences(
        words, baseline, [chunk], "en"
    ) == baseline


def test_chunk_prefix_leak_uses_single_chunk_alignment():
    aligner = ReferenceAligner(FakeTok(), alignment_tokenizer=FakeAlignmentTok())
    first_ctc = np.full((3, 10), -8.0, dtype=np.float32)
    first_ctc[np.arange(3), [9, 8, 9]] = 0.0
    second_ctc = np.full((3, 10), -8.0, dtype=np.float32)
    second_ctc[np.arange(3), [9, WORLD, 9]] = 0.0
    chunks = [
        {
            "ctc": first_ctc,
            "boundary": _boundary(),
            "length": 24,
            "offset": 0.0,
            "text": "hello",
        },
        {
            "ctc": second_ctc,
            "boundary": _boundary(),
            "length": 24,
            "offset": 0.24,
            "text": "world",
        },
    ]
    words, _, _ = aligner._alignment_targets("hello world", "en")
    baseline = [("hello", 0.08, 0.16), ("world", 0.0, 0.08)]

    refined = aligner._refine_internal_silences(
        words, baseline, chunks, "en"
    )

    assert refined[0] == baseline[0]
    assert refined[1][0] == "world"
    assert abs(refined[1][1] - 0.32) < 1e-6
    assert abs(refined[1][2] - 0.40) < 1e-6


if __name__ == "__main__":
    import inspect

    fns = [f for n, f in sorted(globals().items())
           if n.startswith("test_") and inspect.isfunction(f)]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print(len(fns), "tests passed")
