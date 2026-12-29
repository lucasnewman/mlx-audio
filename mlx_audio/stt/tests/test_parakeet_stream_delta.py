from types import SimpleNamespace

import mlx.core as mx
import pytest

from mlx_audio.stt.models.nemo.alignment import (
    AlignedToken,
    sentences_to_result,
    tokens_to_sentences,
)
from mlx_audio.stt.models.parakeet.parakeet import Model

SAMPLE_RATE = 16000


class ScriptedWindows(Model):
    def __init__(self, windows):
        super().__init__(SimpleNamespace(sample_rate=SAMPLE_RATE))
        self.windows = iter(windows)

    def _log_mel_spectrogram(self, audio_data):
        return audio_data

    def decode(self, mel):
        tokens = [AlignedToken(*token) for token in next(self.windows)]
        return [sentences_to_result(tokens_to_sentences(tokens))]


def test_deltas_join_to_the_final_text_when_a_merge_rewrites_the_tail():
    model = ScriptedWindows(
        [
            [
                (1, "The", 0.0, 0.5),
                (2, " bell", 3.6, 0.4),
                (3, " rang", 4.1, 0.4),
                (4, ".", 4.6, 0.3),
            ],
            [
                (3, " rang", 0.1, 0.4),
                (5, " seven", 0.7, 0.4),
                (6, " times", 1.2, 0.4),
            ],
        ]
    )
    audio = mx.ones((7 * SAMPLE_RATE,), dtype=mx.float32)

    results = list(
        model.generate(audio, chunk_duration=5.0, overlap_duration=1.0, stream=True)
    )

    assert "".join(result.text for result in results) == "The bell rang seven times"
    assert results[0].text == "The"


def test_times_cover_only_the_text_in_each_result():
    model = ScriptedWindows(
        [
            [(1, "The", 0.2, 0.5), (2, " bell", 3.6, 0.4)],
            [(3, " rang", 0.7, 0.4)],
        ]
    )
    audio = mx.ones((7 * SAMPLE_RATE,), dtype=mx.float32)

    results = list(
        model.generate(audio, chunk_duration=5.0, overlap_duration=1.0, stream=True)
    )

    assert [result.text for result in results] == ["The", " bell rang"]
    times = [(result.start_time, result.end_time) for result in results]
    assert times[0] == pytest.approx((0.2, 0.7))
    assert times[1] == pytest.approx((3.6, 5.1))


def test_standalone_space_at_chunk_boundary_does_not_extend_word():
    model = ScriptedWindows(
        [
            [
                (1, " Genesis", 0.32, 0.8),
                (2, " ", 1.12, 0.16),
                (3, "1", 1.28, 0.16),
            ],
            [],
        ]
    )
    audio = mx.ones((5 * SAMPLE_RATE,), dtype=mx.float32)

    first, last = model.generate(audio, chunk_duration=3.3, stream=True)

    assert [first.text, last.text] == ["Genesis", " 1"]
    assert first.tokens == last.tokens == [1, 2, 3]
    assert (first.start_time, first.end_time) == pytest.approx((0.32, 1.12))
    assert (last.start_time, last.end_time) == pytest.approx((1.28, 1.44))


def test_whitespace_only_updates_stay_at_last_text_end():
    model = ScriptedWindows(
        [
            [(1, " ", 0.2, 0.1), (2, "one", 3.2, 0.3)],
            [(1, " ", 3.2, 0.1)],
            [],
        ]
    )
    audio = mx.ones((11 * SAMPLE_RATE,), dtype=mx.float32)

    first, middle, last = model.generate(audio, stream=True)

    assert [first.text, middle.text, last.text] == ["", "one", ""]
    assert first.start_time == first.end_time == 0.0
    assert (middle.start_time, middle.end_time) == pytest.approx((3.2, 3.5))
    assert last.start_time == last.end_time == middle.end_time
