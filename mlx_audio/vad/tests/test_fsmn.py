import mlx.core as mx
import numpy as np
import pytest

from mlx_audio.audio_io import read, write

from ..models.fsmn import Model, ModelConfig


@pytest.mark.parametrize(
    "rate, channels", [(8000, 1), (16000, 1), (48000, 1), (48000, 2)]
)
def test_detect_array_matches_wav_timestamps(tmp_path, rate, channels):
    path = tmp_path / "tone.wav"
    tone = np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
    write(path, tone if channels == 1 else np.column_stack((tone, tone)), rate)
    samples, sr = read(path)

    model = Model(ModelConfig())
    # Fix the speech probability so only the audio timeline determines the end.
    model.encoder = lambda x: mx.broadcast_to(
        mx.array([0.01, 0.99]), (1, x.shape[1], 2)
    )
    assert model.detect(str(path)) == [[0, 1000]]
    assert model.detect(samples, sample_rate=sr) == [[0, 1000]]


@pytest.mark.parametrize("samples", [0, 199])
def test_detect_no_complete_frame(samples):
    assert Model(ModelConfig()).detect(np.zeros(samples), sample_rate=8000) == []
