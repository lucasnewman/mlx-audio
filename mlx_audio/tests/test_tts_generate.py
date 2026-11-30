"""Tests for mlx_audio.tts.generate.generate_audio file output paths."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from mlx_audio.audio_io import read
from mlx_audio.tts.audio_player import AudioPlayer
from mlx_audio.tts.generate import generate_audio


@pytest.mark.parametrize("play, stream", [(False, False), (True, False), (False, True)])
def test_generate_audio_writes_bfloat16_output(tmp_path, monkeypatch, play, stream):
    # Exercise the player's sample conversion without opening an output device.
    monkeypatch.setattr(AudioPlayer, "start_stream", lambda self: None)
    sample_rate = 16000
    t = np.arange(1600) / sample_rate
    audio = mx.array(0.5 * np.sin(2 * np.pi * 440 * t), dtype=mx.bfloat16)
    model = SimpleNamespace(
        sample_rate=sample_rate,
        generate=lambda **kwargs: [
            SimpleNamespace(audio=audio, sample_rate=sample_rate, segment_idx=0)
        ],
    )

    assert generate_audio(
        "hello",
        model=model,
        output_path=str(tmp_path),
        file_prefix="out",
        audio_format="wav",
        play=play,
        stream=stream,
        save=True,
        verbose=False,
    )

    written, rate = read(tmp_path / "out_000.wav", dtype="int16")
    assert rate == sample_rate
    assert np.abs(written.astype(np.int32)).max() > 1000
