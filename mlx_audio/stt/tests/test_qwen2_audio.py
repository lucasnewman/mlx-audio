from unittest.mock import Mock, patch

import mlx.core as mx
import pytest

from mlx_audio.stt.models.qwen2_audio import Model


@pytest.mark.parametrize(
    "audio, duration",
    [
        (mx.zeros(160000), 10.0),
        (mx.zeros((160000, 2)), 10.0),
        (mx.zeros((2, 160000)), 10.0),
        (mx.zeros((0, 2)), 0.0),
        ([mx.zeros(64000), mx.zeros(96000)], 10.0),
    ],
)
def test_segment_end_matches_audio_duration(audio, duration):
    model = Model.__new__(Model)
    model._processor = Mock()
    model._processor.tokenizer.decode.return_value = "test"
    model.get_input_embeddings = Mock(
        return_value=(mx.array([1]), mx.zeros((1, 1, 1)), 1)
    )

    with patch("mlx_audio.lm.generate.generate_step", return_value=[]):
        result = model.generate(audio)

    assert result.segments[0]["end"] == pytest.approx(duration)
