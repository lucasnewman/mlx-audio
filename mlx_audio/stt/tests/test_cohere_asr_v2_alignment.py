# SPDX-License-Identifier: Apache-2.0
"""ReferenceAligner cross-chunk alignment on synthetic logits."""

import unicodedata
from unittest.mock import patch

import numpy as np
import pytest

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
        {
            "ctc": _ctc_chunk([BLANK, HELLO, BLANK]),
            "boundary": _boundary(),
            "length": 24,
            "offset": 0.0,
            "text": "hello",
        },
        {
            "ctc": _ctc_chunk([BLANK, WORLD, BLANK]),
            "boundary": _boundary(),
            "length": 24,
            "offset": 0.24,
            "text": "world",
        },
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
        {
            "ctc": _ctc_chunk([BLANK, HELLO, BLANK]),
            "boundary": _boundary_with([(8, 0), (16, 1)]),
            "length": 24,
            "offset": 0.0,
            "text": "hello",
        },
        {
            "ctc": _ctc_chunk([BLANK, WORLD, BLANK]),
            "boundary": _boundary_with([(8, 0), (16, 1)]),
            "length": 24,
            "offset": 0.24,
            "text": "world",
        },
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
        {
            "ctc": _ctc_chunk([HELLO]),
            "boundary": np.zeros((8, 2), np.float32),
            "length": 8,
            "offset": 0.0,
            "text": "hello",
        },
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
        {
            "ctc": _ctc_chunk([BLANK, BLANK]),
            "boundary": _boundary(),
            "length": 16,
            "offset": index * 0.16,
            "text": "",
        }
        for index in range(4)
    ]
    seen_frames = []
    reduced_blank = 2
    paths = [
        np.array(
            [
                reduced_blank,
                0,
                0,
                reduced_blank,
                1,
                reduced_blank,
                reduced_blank,
                reduced_blank,
            ]
        ),
        np.array(
            [
                reduced_blank,
                reduced_blank,
                reduced_blank,
                reduced_blank,
                reduced_blank,
                0,
                1,
                reduced_blank,
            ]
        ),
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


@pytest.mark.parametrize(
    "mode", ["decoded", "supplied", "blank", "too_long", "overlap"]
)
def test_weak_label_does_not_hide_later_decoded_chunks(mode):
    # A weak second label costs more than the next two chunks can recover.
    # The cross-chunk path parks it on the free tail and stalls at that label.
    chunks = []
    for i in range(9):
        scores = _ctc_chunk([BLANK, HELLO, BLANK, BLANK])
        scores[:, WORLD] = -100
        chunks.append(
            dict(
                text="hello",
                ctc=scores,
                boundary=np.zeros((32, 2), dtype=np.float32),
                length=32,
                offset=i * 0.32,
            )
        )
    chunks[0]["text"] = "hello world"
    chunks[0]["ctc"][2, WORLD] = -20
    if mode == "blank":
        chunks[0]["ctc"] = _ctc_chunk([BLANK] * 4)
        chunks[0]["ctc"][:, WORLD] = -100
    elif mode == "too_long":
        chunks[0]["text"] = "hello world " * 5
    elif mode == "overlap":
        chunks[1]["offset"] = 0.1

    text = " ".join(c["text"] for c in chunks) if mode == "supplied" else None
    timed, missed, error = ReferenceAligner(FakeTok(), window=0).align_across(
        text, "en", chunks
    )
    if mode != "decoded":
        assert missed and error
        assert missed[0] == {"text": "world", "index": 1}
        return

    assert not missed and error is None
    assert [w for w, _, _ in timed] == ["hello", "world"] + ["hello"] * 8
    for chunk, (_, start, end) in zip(chunks[1:], timed[2:], strict=True):
        assert start == pytest.approx(chunk["offset"] + 0.08)
        assert end == pytest.approx(chunk["offset"] + 0.16)


def test_decoded_retry_preserves_touching_words_at_chunk_cut():
    # Two identical labels need a separating blank, so the two single-frame
    # chunks only align independently. The first end rounds just past 1.68.
    chunks = [
        dict(
            text="hello",
            ctc=_ctc_chunk([HELLO]),
            boundary=np.zeros((8, 2), dtype=np.float32),
            length=8,
            offset=offset,
        )
        for offset in (1.6, 1.68)
    ]
    timed, missed, error = ReferenceAligner(FakeTok()).align_across(None, "en", chunks)

    assert not missed and error is None
    assert [word for word, _, _ in timed] == ["hello", "hello"]
    assert timed[0][2] == timed[1][1] == 1.68


def test_zero_label_words_do_not_shift_the_rest():
    # punctuation-only words have no CTC labels: they are neither timed nor
    # unaligned, and must not shift the words after them
    chunks = [
        {
            "ctc": _ctc_chunk([BLANK, HELLO, BLANK]),
            "boundary": np.zeros((24, 2), np.float32),
            "length": 24,
            "offset": 0.0,
            "text": "hello",
        },
        {
            "ctc": _ctc_chunk([BLANK, WORLD, BLANK]),
            "boundary": np.zeros((24, 2), np.float32),
            "length": 24,
            "offset": 0.24,
            "text": "world",
        },
    ]
    ra = ReferenceAligner(FakeTok())
    timed, unaligned, error = ra.align_across("hello — world", "en", chunks)
    assert [w for w, _, _ in timed] == ["hello", "world"], timed
    assert not unaligned


def test_empty_transcript_is_not_fatal():
    chunks = [
        {
            "ctc": _ctc_chunk([BLANK, BLANK]),
            "boundary": np.zeros((16, 2), np.float32),
            "length": 16,
            "offset": 0.0,
            "text": "",
        },
    ]
    ra = ReferenceAligner(FakeTok())
    timed, unaligned, error = ra.align_across("— …", "en", chunks)
    assert timed == [] and not unaligned and error is None


def test_fast_speech_splits_head_frames():
    chunks = [
        {
            "ctc": _ctc_chunk([HELLO]),
            "boundary": np.zeros((8, 2), np.float32),
            "length": 8,
            "offset": 0.0,
            "text": "hello world",
        },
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
                {
                    "tokens": self._last_pieces,
                    "ids": list(range(len(self._last_pieces))),
                },
            )()

    aligner = ReferenceAligner(PieceTok(), alignment_tokenizer=FakeAlignmentTok())
    assert aligner._split_words("你好", no_space=True) == ["你", "好"]
    assert aligner._split_words("日本語", no_space=True) == ["日", "本", "語"]
    for language in ("auto", None):
        words, _, _ = aligner._alignment_targets("你好", language)
        assert [word for word, _ in words] == ["你", "好"]

        chunks = []
        for index, (text, path) in enumerate(
            [("你好", [9, 7, 9, 7, 9]), ("hello world", [9, 8, 9, 3, 9])]
        ):
            ctc = np.full((5, 10), -8, dtype=np.float32)
            ctc[np.arange(5), path] = 0
            chunks.append(
                {
                    "ctc": ctc,
                    "length": 40,
                    "offset": index * 0.4,
                    "boundary": np.zeros((40, 2)),
                    "text": text,
                }
            )
        timed, unaligned, error = aligner.align_across(None, language, chunks)
        assert [w for w, _, _ in timed] == ["你", "好", "hello", "world"]
        assert not unaligned and error is None


@pytest.mark.parametrize("length", [3, 4])
def test_split_head_frame_in_padding_reports_unaligned_words(length):
    chunk = {
        "ctc": _ctc_chunk([HELLO]),
        "boundary": np.zeros((length, 2)),
        "length": length,
        "offset": 0.0,
        "text": "hello world",
    }
    timed, missed, error = ReferenceAligner(FakeTok()).align_across(None, "en", [chunk])
    assert timed == []
    assert missed == [{"text": "hello", "index": 0}, {"text": "world", "index": 1}]
    assert "padding" in error


def test_three_chunks_remap_frame_time_to_sample_offsets():
    chunks = [
        {
            "ctc": _ctc_chunk([BLANK, HELLO, BLANK]),
            "boundary": _boundary(),
            "length": 24,
            "offset": 0.0,
            "text": "hello",
        },
        {
            "ctc": _ctc_chunk([BLANK, WORLD, BLANK]),
            "boundary": _boundary(),
            "length": 24,
            "offset": 0.245,
            "text": "world",
        },
        {
            "ctc": _ctc_chunk([BLANK, BLANK, BLANK]),
            "boundary": _boundary(),
            "length": 24,
            "offset": 0.49,
            "text": "",
        },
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
        {
            "ctc": _ctc_chunk([BLANK, HELLO, BLANK]),
            "boundary": _boundary(),
            "length": 24,
            "offset": 0.0,
            "text": "hello",
        },
    ]
    aligner = ReferenceAligner(FakeTok(), window=0, min_duration=100)
    timed, unaligned, error = aligner.align_across("hello", "en", chunks)
    assert timed == [("hello", 0.08, 0.16)]
    assert not unaligned and error and "Infeasible" in error


def test_unaligned_indices_ignore_zero_label_words():
    chunks = [
        {
            "ctc": _ctc_chunk([HELLO]),
            "boundary": np.zeros((8, 2), np.float32),
            "length": 8,
            "offset": 0.0,
            "text": "hello",
        },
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
    waveform = np.concatenate([np.full(1000, 0.1), np.zeros(3000), np.full(1000, 0.1)])
    assert _detect_quiet_spans(waveform, sample_rate=1000) == [(1.0, 4.0)]


def test_quiet_span_detection_can_keep_short_chunk_edge_fragments():
    waveform = np.concatenate([np.full(200, 0.1), np.zeros(200), np.full(200, 0.1)])
    assert _detect_quiet_spans(waveform, sample_rate=1000, min_duration=0.1) == [
        (0.2, 0.4)
    ]


def test_chunk_edge_silence_realigns_words_to_each_side():
    aligner = ReferenceAligner(FakeTok(), alignment_tokenizer=FakeAlignmentTok())
    words, _, _ = aligner._alignment_targets("hello world", "en")
    chunks = [
        {
            "ctc": np.zeros((10, 10), dtype=np.float32),
            "boundary": _boundary(),
            "length": 80,
            "offset": 0.0,
            "text": "hello",
            "edge_silence_spans": [(0.4, 0.8)],
        },
        {
            "ctc": np.zeros((10, 10), dtype=np.float32),
            "boundary": _boundary(),
            "length": 80,
            "offset": 0.8,
            "text": "world",
            "edge_silence_spans": [(0.0, 0.3)],
        },
    ]
    baseline = [("hello", 0.55, 0.60), ("world", 0.95, 1.00)]

    with patch.object(aligner, "_align_row_spans", return_value=([(0, 1)], None)):
        with patch.object(
            aligner,
            "_time_words",
            side_effect=lambda row_words, *_: (
                [(0.2, 0.24)] if row_words[0][0] == "hello" else [(0.4, 0.44)],
                None,
            ),
        ):
            refined = aligner._refine_internal_silences(words, baseline, chunks, "en")

    assert [word for word, _, _ in refined] == ["hello", "world"]
    np.testing.assert_allclose(
        [(start, end) for _, start, end in refined],
        [(0.2, 0.24), (1.2, 1.24)],
    )


def test_chunk_edge_silence_preserves_words_already_outside_gap():
    aligner = ReferenceAligner(FakeTok(), alignment_tokenizer=FakeAlignmentTok())
    words, _, _ = aligner._alignment_targets("hello world", "en")
    chunks = [
        {
            "ctc": np.zeros((10, 10), dtype=np.float32),
            "boundary": _boundary(),
            "length": 80,
            "offset": 0.0,
            "text": "hello",
            "edge_silence_spans": [(0.4, 0.8)],
        },
        {
            "ctc": np.zeros((10, 10), dtype=np.float32),
            "boundary": _boundary(),
            "length": 80,
            "offset": 0.8,
            "text": "world",
            "edge_silence_spans": [(0.0, 0.3)],
        },
    ]
    baseline = [("hello", 0.2, 0.24), ("world", 1.2, 1.24)]

    with patch.object(aligner, "_align_row_spans", return_value=([(0, 1)], None)):
        with patch.object(
            aligner,
            "_time_words",
            side_effect=lambda row_words, *_: (
                [(0.2, 0.24)] if row_words[0][0] == "hello" else [(0.4, 0.44)],
                None,
            ),
        ):
            refined = aligner._refine_internal_silences(words, baseline, chunks, "en")

    assert refined == baseline


def test_internal_pause_realigns_swallowed_words_and_retimes_previous():
    aligner = ReferenceAligner(FakeTok(), alignment_tokenizer=FakeAlignmentTok())
    words, _, _ = aligner._alignment_targets("hello world hello world there", "en")
    head_frames = 100
    logits = np.full((head_frames, 10), -8.0, dtype=np.float32)
    logits[:, ALIGNMENT_BLANK] = 4.0
    logits[30:, :] = -100.0
    for frame, label in (
        [(frame, HELLO) for frame in range(0, 10)]
        + [(frame, WORLD) for frame in range(12, 17)]
        + [(frame, HELLO) for frame in range(20, 25)]
        + [(frame, WORLD) for frame in range(25, 30)]
        + [(frame, 7) for frame in range(70, 75)]
    ):
        logits[frame, :] = -8.0
        logits[frame, label] = 8.0
    chunk = {
        "ctc": logits,
        "boundary": np.zeros((head_frames * 8, 2), dtype=np.float32),
        "length": head_frames * 8,
        "offset": 0.0,
        "text": "hello world hello world there",
        "silence_spans": [],
        "edge_silence_spans": [(2.4, 4.8)],
    }
    baseline = [
        ("hello", 0.0, 0.8),
        ("world", 0.96, 2.5),
        ("hello", 2.5, 5.0),
        ("world", 4.9, 5.2),
        ("there", 5.2, 6.0),
    ]

    updates = aligner._resegment_chunk_silences(chunk, words, baseline)

    assert set(updates) == {1, 2, 3, 4}
    np.testing.assert_allclose(
        [(updates[i][1], updates[i][2]) for i in sorted(updates)],
        [(0.96, 1.36), (1.6, 1.68), (1.68, 2.4), (4.8, 6.0)],
        atol=1e-6,
    )
    chunk["edge_silence_spans"] = [(2.4, 3.2)]
    assert aligner._resegment_chunk_silences(chunk, words, baseline) == {}


def test_compressed_chunk_tail_uses_local_alignment():
    # A failed double-blank cut lets the next chunk's labels leak into the
    # previous tail: "hello" collapses to 60 ms and "world" absorbs it.
    # The chunk-local row alignment must restore both words.
    aligner = ReferenceAligner(FakeTok(), alignment_tokenizer=FakeAlignmentTok())
    words, _, _ = aligner._alignment_targets("hello world", "en")
    chunks = [
        {
            "ctc": np.zeros((10, 10), dtype=np.float32),
            "boundary": _boundary(),
            "length": 160,
            "offset": 0.0,
            "text": "hello world",
        },
        {
            "ctc": np.zeros((10, 10), dtype=np.float32),
            "boundary": _boundary(),
            "length": 80,
            "offset": 1.6,
            "text": "",
        },
    ]
    baseline = [("hello", 0.30, 0.36), ("world", 0.36, 1.00)]

    with patch.object(
        aligner, "_align_row_spans", return_value=([(0, 1), (1, 2)], None)
    ):
        with patch.object(
            aligner,
            "_time_words",
            return_value=([(0.30, 0.95), (0.96, 1.50)], None),
        ):
            refined = aligner._refine_internal_silences(words, baseline, chunks, "en")

    assert refined == [("hello", 0.30, 0.95), ("world", 0.96, 1.50)]


def test_normal_chunk_tail_is_not_rewritten():
    aligner = ReferenceAligner(FakeTok(), alignment_tokenizer=FakeAlignmentTok())
    words, _, _ = aligner._alignment_targets("hello world", "en")
    chunks = [
        {
            "ctc": np.zeros((10, 10), dtype=np.float32),
            "boundary": _boundary(),
            "length": 160,
            "offset": 0.0,
            "text": "hello world",
        },
        {
            "ctc": np.zeros((10, 10), dtype=np.float32),
            "boundary": _boundary(),
            "length": 80,
            "offset": 1.6,
            "text": "",
        },
    ]
    baseline = [("hello", 0.30, 0.95), ("world", 0.96, 1.50)]

    with patch.object(
        aligner, "_align_row_spans", return_value=([(0, 1), (1, 2)], None)
    ):
        with patch.object(
            aligner,
            "_time_words",
            return_value=([(0.30, 0.95), (0.96, 1.50)], None),
        ):
            refined = aligner._refine_internal_silences(words, baseline, chunks, "en")

    assert refined == baseline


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
    refined = aligner._refine_internal_silences(words, baseline, [chunk], "en")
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
    assert aligner._refine_internal_silences(words, baseline, [chunk], "en") == baseline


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

    refined = aligner._refine_internal_silences(words, baseline, chunks, "en")

    assert refined[0] == baseline[0]
    assert refined[1][0] == "world"
    assert abs(refined[1][1] - 0.32) < 1e-6
    assert abs(refined[1][2] - 0.40) < 1e-6


def _notch_frame_rms():
    frame_rms = np.full(600, 0.005, dtype=np.float32)
    frame_rms[0:300] = 0.1
    frame_rms[300:308] = 0.005
    frame_rms[308:360] = 0.1
    frame_rms[360:375] = 0.005
    frame_rms[375:450] = 0.1
    return frame_rms


def test_numeric_onset_pulls_back_to_short_pause_after_previous_word():
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": _notch_frame_rms(), "offset": 0.0}
    timed = [("than", 2.90, 3.00), ("200", 3.75, 4.46)]

    aligner._refine_chunk_quiet_onsets(chunk, timed)

    assert timed[0] == ("than", 2.90, 3.00)
    assert timed[1][0] == "200"
    assert abs(timed[1][1] - 3.08) < 1e-6
    assert timed[1][2] == 4.46


def test_numeric_onset_keeps_pause_not_adjacent_to_previous_word():
    # The 1977-style case: 0.2 s of speech between the previous word and the
    # notch means the notch is not the pause before the number's first word.
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": _notch_frame_rms(), "offset": 0.0}
    timed = [("In", 2.70, 2.80), ("1977,", 3.75, 4.46)]

    aligner._refine_chunk_quiet_onsets(chunk, timed)

    assert timed == [("In", 2.70, 2.80), ("1977,", 3.75, 4.46)]


def test_quiet_onset_rule_ignores_non_numeric_words():
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": _notch_frame_rms(), "offset": 0.0}
    timed = [("than", 2.90, 3.00), ("hundred", 3.75, 4.46)]

    aligner._refine_chunk_quiet_onsets(chunk, timed)

    assert timed == [("than", 2.90, 3.00), ("hundred", 3.75, 4.46)]


def test_numeric_onset_starts_at_first_voiced_frame_after_long_silence():
    # "2,000" = "two" + "thousand": the pause after the previous word is
    # followed by silence, then the first spoken word.  The start must move to
    # the first voiced frame, not into the silence.
    frame_rms = np.full(600, 0.005, dtype=np.float32)
    frame_rms[0:300] = 0.1
    frame_rms[360:420] = 0.1
    frame_rms[450:600] = 0.1
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": frame_rms, "offset": 0.0}
    timed = [("almost", 2.85, 3.00), ("2,000", 4.50, 5.20)]

    aligner._refine_chunk_quiet_onsets(chunk, timed)

    assert timed[0] == ("almost", 2.85, 3.00)
    assert timed[1][0] == "2,000"
    assert abs(timed[1][1] - 3.60) < 1e-6
    assert timed[1][2] == 5.20


def test_numeric_onset_does_not_pull_into_silence_before_current_start():
    frame_rms = np.full(600, 0.005, dtype=np.float32)
    frame_rms[0:300] = 0.1
    frame_rms[375:600] = 0.1
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": frame_rms, "offset": 0.0}
    timed = [("Minute", 2.90, 3.00), ("0.62", 3.75, 4.46)]

    aligner._refine_chunk_quiet_onsets(chunk, timed)

    assert timed == [("Minute", 2.90, 3.00), ("0.62", 3.75, 4.46)]


def test_compressed_word_split_uses_internal_notch():
    frame_rms = np.full(600, 0.005, dtype=np.float32)
    frame_rms[0:300] = 0.1
    frame_rms[306:335] = 0.1
    frame_rms[343:355] = 0.1
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": frame_rms, "offset": 0.0}
    timed = [("jack", 2.95, 3.01), ("o'", 3.01, 3.55)]

    aligner._refine_compressed_word_splits(chunk, timed)

    assert timed[0] == ("jack", 2.95, 3.43)
    assert timed[1] == ("o'", 3.43, 3.55)


def test_compressed_word_split_ignores_function_words():
    frame_rms = np.full(600, 0.005, dtype=np.float32)
    frame_rms[0:300] = 0.1
    frame_rms[306:335] = 0.1
    frame_rms[343:355] = 0.1
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": frame_rms, "offset": 0.0}
    timed = [("are", 2.95, 3.01), ("12", 3.01, 3.55)]

    aligner._refine_compressed_word_splits(chunk, timed)

    assert timed == [("are", 2.95, 3.01), ("12", 3.01, 3.55)]


def test_compressed_word_split_requires_internal_notch():
    frame_rms = np.full(600, 0.005, dtype=np.float32)
    frame_rms[0:300] = 0.1
    frame_rms[306:355] = 0.1
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": frame_rms, "offset": 0.0}
    timed = [("jack", 2.95, 3.01), ("o'", 3.01, 3.55)]

    aligner._refine_compressed_word_splits(chunk, timed)

    assert timed == [("jack", 2.95, 3.01), ("o'", 3.01, 3.55)]


def test_orphaned_repeat_moves_stub_into_following_speech():
    frame_rms = np.full(600, 0.0005, dtype=np.float32)
    frame_rms[185:287] = 0.1
    boundary = np.full((600, 2), -5.0, dtype=np.float32)
    boundary[250] = 5.0
    aligner = ReferenceAligner(FakeTok())
    chunk = {
        "frame_rms": frame_rms,
        "boundary": boundary,
        "offset": 0.0,
        "length": 600,
    }
    timed = [
        ("Norden.", 1.00, 1.20),
        ("Long,", 1.20, 1.26),
        ("long", 1.85, 2.87),
    ]

    aligner._refine_orphaned_repeat_words(chunk, timed)

    assert timed == [
        ("Norden.", 1.00, 1.20),
        ("Long,", 1.85, 2.50),
        ("long", 2.50, 2.87),
    ]


def test_orphaned_repeat_keeps_voiced_stub():
    frame_rms = np.full(600, 0.0005, dtype=np.float32)
    frame_rms[120:126] = 0.1
    frame_rms[185:287] = 0.1
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": frame_rms, "offset": 0.0, "length": 600}
    timed = [
        ("Long,", 1.20, 1.26),
        ("long", 1.85, 2.87),
    ]

    aligner._refine_orphaned_repeat_words(chunk, timed)

    assert timed == [
        ("Long,", 1.20, 1.26),
        ("long", 1.85, 2.87),
    ]


def test_tail_trim_pulls_word_end_out_of_long_silence():
    frame_rms = np.full(600, 0.005, dtype=np.float32)
    frame_rms[0:300] = 0.1
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": frame_rms, "offset": 0.0, "length": 600}
    timed = [("Portuguese.", 2.60, 6.00)]

    timed = aligner._trim_word_tails_at_silence(timed, [chunk])

    assert timed == [("Portuguese.", 2.60, 3.02)]


def test_tail_trim_uses_chunk_offset():
    frame_rms = np.full(600, 0.005, dtype=np.float32)
    frame_rms[0:300] = 0.1
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": frame_rms, "offset": 10.0, "length": 600}
    timed = [("trembling.", 12.60, 16.00)]

    timed = aligner._trim_word_tails_at_silence(timed, [chunk])

    assert timed == [("trembling.", 12.60, 13.02)]


def test_tail_trim_keeps_short_trailing_silence():
    frame_rms = np.full(600, 0.005, dtype=np.float32)
    frame_rms[0:300] = 0.1
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": frame_rms, "offset": 0.0, "length": 600}
    timed = [("word", 2.60, 3.30)]

    timed = aligner._trim_word_tails_at_silence(timed, [chunk])

    assert timed == [("word", 2.60, 3.30)]


def test_head_trim_pulls_word_start_out_of_long_silence():
    frame_rms = np.full(600, 0.0005, dtype=np.float32)
    frame_rms[350:400] = 0.1
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": frame_rms, "offset": 0.0, "length": 600}
    timed = [("Blizzards", 2.60, 4.00)]

    aligner._trim_word_heads_at_silence(chunk, timed)

    assert timed == [("Blizzards", 3.48, 4.00)]


def test_head_trim_ignores_short_leading_pause():
    frame_rms = np.full(600, 0.0005, dtype=np.float32)
    frame_rms[290:400] = 0.1
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": frame_rms, "offset": 0.0, "length": 600}
    timed = [("word", 2.60, 4.00)]

    aligner._trim_word_heads_at_silence(chunk, timed)

    assert timed == [("word", 2.60, 4.00)]


def test_head_trim_ignores_soft_fricative():
    # A short sub-55 dB onset (the "F" in "Fun") is not a long silence.
    frame_rms = np.full(600, 0.0005, dtype=np.float32)
    frame_rms[268:318] = 0.003
    frame_rms[318:400] = 0.1
    aligner = ReferenceAligner(FakeTok())
    chunk = {"frame_rms": frame_rms, "offset": 0.0, "length": 600}
    timed = [("Fun", 2.60, 4.00)]

    aligner._trim_word_heads_at_silence(chunk, timed)

    assert timed == [("Fun", 2.60, 4.00)]


def test_align_across_trims_tail_word_stretched_over_silence():
    class RepeatedAlignmentTok:
        def token_to_id(self, token):
            return 9 if token == "▁" else None

        def encode(self, text, add_special_tokens=False):
            class Result:
                ids = {"hello": [8, 8]}.get(text, [7])

            return Result()

    head_frames = 250
    ctc = np.full((head_frames, 10), -8.0, dtype=np.float32)
    ctc[:, 9] = 0.0
    ctc[0, 8] = 0.0
    ctc[190, 8] = 0.0
    ctc[0, 9] = -8.0
    ctc[190, 9] = -8.0
    frame_rms = np.full(2000, 0.005, dtype=np.float32)
    frame_rms[:50] = 0.1
    chunk = {
        "ctc": ctc,
        "boundary": np.zeros((2000, 2), dtype=np.float32),
        "length": 2000,
        "offset": 0.0,
        "text": "hello",
        "frame_rms": frame_rms,
    }

    timed, unaligned, error = ReferenceAligner(
        FakeTok(),
        alignment_tokenizer=RepeatedAlignmentTok(),
        min_duration=0,
    ).align_across("hello", "en", [chunk])

    assert not unaligned and error is None
    assert timed == [("hello", 0.0, 0.52)]


@pytest.mark.parametrize("start", [0, 65])
def test_blank_only_interval_does_not_steal_words(start):
    path = [BLANK] * 100
    path[start + 3] = HELLO
    path[start + 8] = WORLD
    chunk = {
        "ctc": _ctc_chunk(path),
        "length": 800,
        "offset": 0.0,
        "boundary": np.zeros((800, 2)),
        "text": "hello world",
        "edge_silence_spans": [(2.0, 4.0)],
    }
    timed, missed, error = ReferenceAligner(FakeTok()).align_across(None, "en", [chunk])
    assert not missed and error is None
    assert [word for word, _, _ in timed] == ["hello", "world"]
    assert [t[1] for t in timed] == pytest.approx(
        [(start + 3) * 0.08, (start + 8) * 0.08]
    )


def test_far_cross_chunk_drift_recovers_both_sides():
    chunks = []
    for offset, text, label in [(0.0, "hello", HELLO), (1.6, "world", WORLD)]:
        path = [BLANK] * 20
        path[10] = label
        chunks.append(
            {
                "ctc": _ctc_chunk(path),
                "length": 160,
                "offset": offset,
                "boundary": np.zeros((160, 2)),
                "text": text,
            }
        )
    aligner = ReferenceAligner(FakeTok())
    words, _, _ = aligner._alignment_targets("hello world", "en")
    baseline = [("hello", 0.0, 0.08), ("world", 0.8, 0.88)]
    refined = aligner._refine_internal_silences(words, baseline, chunks, "en")
    assert [s for _, s, _ in refined] == pytest.approx([0.8, 2.4])


def test_local_prefix_cannot_overlap_stable_neighbor():
    chunks = [
        {
            "ctc": _ctc_chunk([BLANK] * 10),
            "boundary": np.zeros((80, 2)),
            "length": 80,
            "offset": 0.0,
            "text": "",
        },
        {
            "ctc": _ctc_chunk([HELLO, HELLO, HELLO, WORLD, BLANK]),
            "boundary": np.zeros((40, 2)),
            "length": 40,
            "offset": 0.8,
            "text": "hello world",
        },
    ]
    aligner = ReferenceAligner(FakeTok())
    words, _, _ = aligner._alignment_targets("hello world", "en")
    baseline = [("hello", 0.56, 0.64), ("world", 0.96, 1.12)]
    # The first local span ends at 1.04, past the retained second start.
    refined = aligner._refine_internal_silences(words, baseline, chunks, "en")
    assert refined[0][2] <= refined[1][1]
