import io
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mlx_audio.audio_io import write
from mlx_audio.server import app, model_provider
from mlx_audio.stt.models.whisper import Model
from mlx_audio.stt.models.whisper.decoding import DecodingResult


@pytest.mark.parametrize("prompt", [None, "Acme Labs"])
def test_transcription_prompt_reaches_whisper_decoder(monkeypatch, prompt):
    prompts = []

    class Whisper(Model):
        def __init__(self):
            self.dims = SimpleNamespace(n_mels=80, n_audio_ctx=1500)
            self.dtype = mx.float32

        def get_tokenizer(self, **kwargs):
            return SimpleNamespace(
                encode=lambda text: list(text.encode()),
                decode=lambda tokens: bytes(tokens).decode(),
                eot=256,
                timestamp_begin=257,
            )

        def decode(self, mel, options):
            prompts.append(bytes(options.prompt).decode())
            return DecodingResult(
                audio_features=None,
                language="en",
                tokens=list(b"hello"),
                avg_logprob=0.0,
                no_speech_prob=0.0,
                temperature=0.0,
                compression_ratio=1.0,
            )

    model = Whisper()
    monkeypatch.setattr(model_provider, "load_model", lambda name: model)
    audio = io.BytesIO()
    write(audio, np.zeros(1600, dtype=np.float32), 16000, format="wav")
    data = {"model": "whisper", "language": "en", "response_format": "json"}
    if prompt is not None:
        data["prompt"] = prompt
    with TestClient(app) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            data=data,
            files={"file": ("clip.wav", audio.getvalue(), "audio/wav")},
        )

    assert response.json() == {"text": "hello"}
    assert prompts == [" Acme Labs" if prompt else ""]
