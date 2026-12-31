from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mlx_audio.server import app, model_provider
from mlx_audio.tts.models.kitten_tts.kitten_tts import Model, TextCleaner


class TinyKitten(Model):
    def __init__(self):
        self.config = SimpleNamespace(sample_rate=24000)
        self.voices = {
            "expr-voice-5-m": np.full((1, 1), 0.25, dtype=np.float32),
            "other": np.full((1, 1), 0.5, dtype=np.float32),
        }
        self.voice_aliases = {}
        self.speed_priors = {}
        self.context_length = 128
        self._text_cleaner = TextCleaner()
        self._preprocessor = str
        self._phonemizer = SimpleNamespace(phonemize=lambda texts: texts)

    def __call__(self, input_ids, ref_s, speed):
        return mx.broadcast_to(ref_s, (1, 512))


@pytest.mark.parametrize("stream", [False, True])
def test_speech_uses_kitten_default_voice_when_omitted(monkeypatch, stream):
    model = TinyKitten()
    monkeypatch.setattr(model_provider, "load_model", lambda name: model)
    with TestClient(app, raise_server_exceptions=False) as client:

        def speak(**options):
            response = client.post(
                "/v1/audio/speech",
                json={
                    "model": "kitten",
                    "input": "Hello",
                    "response_format": "wav",
                    "stream": stream,
                    **options,
                },
            )
            assert response.status_code == 200
            assert response.content.startswith(b"RIFF")
            return response.content

        default = speak(voice="expr-voice-5-m")
        assert speak(voice="other") != default
        assert speak() == default
