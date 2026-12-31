from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_audio.stt.models.fish_omni.encoder import waveform
from mlx_audio.tts.models.zonos3.model import Model
from mlx_audio.utils import resample_audio, trim_silence


def test_resample_bfloat16_audio():
    audio = mx.ones((4096,), dtype=mx.bfloat16)
    result = resample_audio(audio, 24000, 16000)
    expected = resample_audio(audio.astype(mx.float32), 24000, 16000)
    assert isinstance(result, mx.array) and result.dtype == mx.float32
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("length", [0, 2047, 2048, 4096])
def test_trim_bfloat16_audio(length):
    audio = mx.ones((length,), dtype=mx.bfloat16)
    result = trim_silence(audio)
    assert isinstance(result, mx.array) and result.dtype == mx.float32
    np.testing.assert_array_equal(result, trim_silence(audio.astype(mx.float32)))


@pytest.mark.parametrize("dtype, level", [(np.int16, 256), (np.float16, 1e-4)])
@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_trim_silence_matches_float32(dtype, level):
    audio = np.zeros(12288, dtype=dtype)
    audio[4096:8192] = level
    with np.errstate(all="raise"):
        result = trim_silence(audio)
    expected = trim_silence(audio.astype(np.float32))
    assert isinstance(result, np.ndarray) and result.dtype == np.float32
    assert 0 < len(result) < len(audio)
    np.testing.assert_array_equal(result, expected)


def test_fish_waveform_bfloat16_audio():
    audio = mx.ones((4096,), dtype=mx.bfloat16)
    result = waveform(audio)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, waveform(audio.astype(mx.float32)))


def test_zonos3_bfloat16_reference_audio():
    model = SimpleNamespace(
        sample_rate=Model.sample_rate,
        _speaker_encoder=SimpleNamespace(embed=lambda pcm: pcm),
    )
    audio = mx.ones((4096,), dtype=mx.bfloat16)
    result = Model.extract_speaker_embedding(model, audio)
    assert isinstance(result, np.ndarray) and result.dtype == np.float32
    np.testing.assert_array_equal(result, np.ones(4096, dtype=np.float32))
