import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from mlx_audio import server
from mlx_audio.server import app, model_provider


@pytest.fixture
def speak(monkeypatch):
    with TestClient(app, raise_server_exceptions=False) as client:

        def post(generate, stream, response_format="pcm"):
            model = SimpleNamespace(generate=generate)
            monkeypatch.setattr(model_provider, "load_model", lambda name: model)
            return client.post(
                "/v1/audio/speech",
                json={
                    "model": "test",
                    "input": "Hello",
                    "response_format": response_format,
                    "stream": stream,
                },
            )

        yield post


@pytest.mark.parametrize("stream", [False, True])
def test_speech_without_audio_returns_error(speak, stream):
    response = speak(lambda text, **kwargs: iter(()), stream)
    assert response.status_code == 400
    assert response.json() == {"detail": "No audio generated"}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("response_format", ["pcm", "wav"])
def test_speech_with_zero_samples_returns_error(speak, stream, response_format):
    def generate(text, **kwargs):
        yield SimpleNamespace(audio=np.empty(0, dtype=np.float32), sample_rate=24000)

    response = speak(generate, stream, response_format)
    assert response.status_code == 400
    assert response.json() == {"detail": "No audio generated"}
    assert "content-disposition" not in response.headers


@pytest.mark.parametrize("stream", [False, True])
def test_speech_failure_before_first_chunk_returns_error(speak, stream):
    def generate(text, **kwargs):
        raise RuntimeError("decoder failed")

    response = speak(generate, stream)
    assert response.status_code == 500
    assert "content-disposition" not in response.headers


@pytest.mark.parametrize("stream", [False, True])
def test_speech_preserves_first_and_subsequent_audio(speak, stream):
    def generate(text, **kwargs):
        for samples in ([100, -200], [300, -400]):
            yield SimpleNamespace(
                audio=np.array(samples, dtype=np.int16), sample_rate=24000
            )

    response = speak(generate, stream)
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/pcm"
    assert (
        response.content == np.array([100, -200, 300, -400], dtype=np.int16).tobytes()
    )


@pytest.mark.parametrize("version", ["2.3", "2.4"])
async def test_disconnect_before_first_audio_cancels_inference(monkeypatch, version):
    waiting = asyncio.Event()
    handle = Mock()
    broker = Mock()
    broker.submit.return_value = handle

    async def wait_for_audio(handle):
        waiting.set()
        await asyncio.Event().wait()

    async def disconnect():
        await waiting.wait()
        return {"type": "http.disconnect"}

    monkeypatch.setattr(server, "_preflight_model_load", AsyncMock())
    monkeypatch.setattr(server, "get_inference_broker", lambda: broker)
    monkeypatch.setattr(server, "_next_inference_chunk", wait_for_audio)
    send = AsyncMock()
    async with asyncio.timeout(5):
        response = await server.tts_speech(
            server.SpeechRequest(model="test", input="Hello", stream=True),
        )
        await response(
            {"type": "http", "asgi": {"spec_version": version}}, disconnect, send
        )

    handle.cancel.assert_called_once()
    send.assert_not_awaited()
