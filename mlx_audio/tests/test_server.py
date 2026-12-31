import asyncio
import functools
import inspect
import io
import json
import os
import queue
import sys
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import mlx.core as mx
import numpy as np
import pytest
from huggingface_hub.errors import RepositoryNotFoundError

from mlx_audio.audio_io import read as audio_read
from mlx_audio.audio_io import write as audio_write

# python-multipart is required for FastAPI file uploads
pytest.importorskip("multipart", reason="python-multipart is required for server tests")

from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect

from mlx_audio import server
from mlx_audio.server import _InferenceStreamingResponse, _stream_transcription, app
from mlx_audio.server_inference import InferenceResultChunk
from mlx_audio.stt.tests.test_phonon2 import checkpoint as phonon2_checkpoint
from mlx_audio.utils import resample_audio


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture(autouse=True)
def mock_model_provider():
    # mock the model_provider.load_model method
    with patch(
        "mlx_audio.server.model_provider", new_callable=AsyncMock
    ) as mock_provider:
        mock_provider.load_model = MagicMock()
        yield mock_provider


@pytest.fixture
def model_cache(monkeypatch):
    loader = MagicMock(side_effect=lambda name: object())
    clear_cache = MagicMock()
    monkeypatch.setattr(server, "load_model", loader)
    monkeypatch.setattr(server.mx, "clear_cache", clear_cache)
    return server.ModelProvider(), loader, clear_cache


@pytest.mark.parametrize("raw_limit", [None, "", "0", "invalid", "-1"])
def test_model_cache_unlimited(monkeypatch, model_cache, raw_limit):
    provider, loader, clear_cache = model_cache
    if raw_limit is None:
        monkeypatch.delenv("MLX_AUDIO_MAX_LOADED_MODELS", raising=False)
    else:
        monkeypatch.setenv("MLX_AUDIO_MAX_LOADED_MODELS", raw_limit)

    if raw_limit in ("invalid", "-1"):
        with pytest.warns(RuntimeWarning, match="MLX_AUDIO_MAX_LOADED_MODELS"):
            for name in ("A", "B", "C"):
                provider.load_model(name)
    else:
        for name in ("A", "B", "C"):
            provider.load_model(name)
        assert provider.load_model("A") is provider.models["A"]

    assert asyncio.run(provider.get_available_models()) == ["A", "B", "C"]
    assert loader.call_count == 3
    clear_cache.assert_not_called()


@pytest.mark.parametrize("refresh", [False, True])
def test_model_cache_evicts_after_loading(monkeypatch, model_cache, refresh):
    provider, loader, clear_cache = model_cache
    monkeypatch.setenv("MLX_AUDIO_MAX_LOADED_MODELS", "2")
    first = provider.load_model("A")
    provider.load_model("B")
    if refresh:
        assert provider.load_model("A") is first
    clear_cache.assert_not_called()
    remaining = "A" if refresh else "B"

    def load_third(name):
        assert name == "C"
        assert list(provider.models) == (["B", "A"] if refresh else ["A", "B"])
        clear_cache.assert_not_called()
        return object()

    loader.side_effect = load_third
    provider.load_model("C")
    assert asyncio.run(provider.get_available_models()) == [remaining, "C"]
    assert loader.call_count == 3
    clear_cache.assert_called_once_with()
    assert asyncio.run(provider.remove_model(remaining))
    assert not asyncio.run(provider.remove_model(remaining))
    assert asyncio.run(provider.get_available_models()) == ["C"]


def test_model_cache_failed_load_preserves_cached_models(monkeypatch, model_cache):
    provider, loader, clear_cache = model_cache
    monkeypatch.setenv("MLX_AUDIO_MAX_LOADED_MODELS", "0")
    for name in ("A", "B", "C"):
        provider.load_model(name)
    cached = list(provider.models.items())

    monkeypatch.setenv("MLX_AUDIO_MAX_LOADED_MODELS", "2")
    loader.side_effect = RuntimeError("load failed")
    with pytest.raises(RuntimeError, match="load failed"):
        provider.load_model("D")

    assert list(provider.models.items()) == cached
    clear_cache.assert_not_called()


def _start_model_load(provider, name):
    outcome = {}

    def load():
        try:
            outcome["model"] = provider.load_model(name)
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=load, daemon=True)
    thread.start()
    return thread, outcome


def _model_load_result(worker):
    thread, outcome = worker
    thread.join(timeout=5)
    assert not thread.is_alive(), "Model load worker did not finish"
    if "error" in outcome:
        raise outcome["error"]
    return outcome["model"]


def test_model_cache_hit_during_slow_miss(monkeypatch, model_cache):
    provider, loader, _ = model_cache
    monkeypatch.setenv("MLX_AUDIO_MAX_LOADED_MODELS", "2")
    cached = provider.load_model("A")
    loading = threading.Event()
    release = threading.Event()

    def load_slow_model(name):
        assert name == "B"
        loading.set()
        assert release.wait(timeout=10)
        return object()

    loader.side_effect = load_slow_model
    miss = _start_model_load(provider, "B")
    try:
        assert loading.wait(timeout=5)
        hit = _start_model_load(provider, "A")
        assert _model_load_result(hit) is cached
    finally:
        release.set()
        _model_load_result(miss)


def test_model_cache_trims_after_concurrent_misses(monkeypatch, model_cache):
    provider, loader, clear_cache = model_cache
    monkeypatch.setenv("MLX_AUDIO_MAX_LOADED_MODELS", "1")
    first_loading = threading.Event()
    release_first = threading.Event()

    def load_concurrently(name):
        if name == "A":
            first_loading.set()
            assert release_first.wait(timeout=10)
        return object()

    loader.side_effect = load_concurrently
    first = _start_model_load(provider, "A")
    try:
        assert first_loading.wait(timeout=5)
        second = _start_model_load(provider, "B")
        second_model = _model_load_result(second)
        assert list(provider.models.items()) == [("B", second_model)]
        clear_cache.assert_not_called()
    finally:
        release_first.set()
        first_model = _model_load_result(first)

    assert list(provider.models.items()) == [("A", first_model)]
    clear_cache.assert_called_once_with()


def test_model_cache_concurrent_misses_for_same_key(monkeypatch, model_cache):
    provider, loader, _ = model_cache
    monkeypatch.setenv("MLX_AUDIO_MAX_LOADED_MODELS", "1")
    first_entered = threading.Event()
    second_entered = threading.Event()
    release_both = threading.Event()
    release_second = threading.Event()
    first_model, second_model = object(), object()

    def load_concurrently(name):
        assert name == "A"
        if not first_entered.is_set():
            first_entered.set()
            assert release_both.wait(timeout=10)
            return first_model

        second_entered.set()
        assert release_both.wait(timeout=10)
        assert release_second.wait(timeout=10)
        return second_model

    loader.side_effect = load_concurrently
    first = _start_model_load(provider, "A")
    second = None
    try:
        assert first_entered.wait(timeout=5)
        second = _start_model_load(provider, "A")
        assert second_entered.wait(timeout=5)
        release_both.set()
        assert _model_load_result(first) is first_model
    finally:
        release_both.set()
        release_second.set()
        if second is not None:
            second_result = _model_load_result(second)
        _model_load_result(first)

    assert second_result is first_model
    assert list(provider.models.items()) == [("A", first_model)]
    assert loader.call_count == 2


@pytest.mark.parametrize(
    ("cli_args", "expected"), [([], "4"), (["0"], "0"), (["2"], "2")]
)
def test_max_loaded_models_cli(monkeypatch, tmp_path, cli_args, expected):
    monkeypatch.setenv("MLX_AUDIO_MAX_LOADED_MODELS", "4")
    argv = ["mlx_audio.server", "--log-dir", str(tmp_path)]
    if cli_args:
        argv.extend(["--max-loaded-models", *cli_args])
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(server, "setup_cors", MagicMock())

    def check_environment(*args, **kwargs):
        assert os.environ["MLX_AUDIO_MAX_LOADED_MODELS"] == expected

    run = MagicMock(side_effect=check_environment)
    monkeypatch.setattr(server.uvicorn, "run", run)

    server.main()

    assert os.environ["MLX_AUDIO_MAX_LOADED_MODELS"] == expected
    run.assert_called_once()


def test_list_models_empty(client, mock_model_provider):
    # mock the model_provider.get_available_models method
    mock_model_provider.get_available_models = AsyncMock(return_value=[])
    response = client.get("/v1/models")
    assert response.status_code == 200
    assert response.json() == {"object": "list", "data": []}


def test_list_models_with_data(client, mock_model_provider):
    # Test that the list_models endpoint
    mock_model_provider.get_available_models = AsyncMock(
        return_value=["model1", "model2"]
    )
    response = client.get("/v1/models")
    assert response.status_code == 200
    data = response.json()
    assert data["object"] == "list"
    assert len(data["data"]) == 2
    assert data["data"][0]["id"] == "model1"
    assert data["data"][1]["id"] == "model2"


def test_add_model(client, mock_model_provider):
    # Test that the add_model endpoint
    response = client.post("/v1/models?model_name=test_model")
    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "message": "Model test_model added successfully",
    }
    mock_model_provider.load_model.assert_called_once_with("test_model")


def test_preloaded_model_runs_on_its_loading_thread(client, monkeypatch, model_cache):
    provider, loader, _ = model_cache
    monkeypatch.setattr(server, "model_provider", provider)

    threads = []

    def load(name):
        threads.append(threading.current_thread())

        def generate(audio):
            threads.append(threading.current_thread())
            return {"text": "hello"}

        return SimpleNamespace(generate=generate)

    loader.side_effect = load
    assert client.post("/v1/models?model_name=probe").status_code == 200
    result = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", _make_transcription_audio_buffer(), "audio/wav")},
        data={"model": "probe"},
    )
    assert result.status_code == 200
    assert result.json()["text"] == "hello"
    loader.assert_called_once_with("probe")
    load_thread, inference_thread = threads
    assert load_thread is inference_thread


@pytest.mark.parametrize("streaming", [True, False])
def test_preloaded_phonon2_websocket(
    client, monkeypatch, phonon2_checkpoint, streaming
):
    """A model loaded on the inference worker must also run on the WebSocket thread."""
    monkeypatch.setattr(server, "model_provider", server.ModelProvider())
    monkeypatch.setattr(server, "INFERENCE_BROKER", None)
    name = str(phonon2_checkpoint)
    with client:
        response = client.post("/v1/models", params={"model_name": name})
        assert response.status_code == 200, response.text
        preloaded = server.model_provider.models[name]
        with client.websocket_connect("/v1/audio/transcriptions/realtime") as ws:
            ws.send_json({"model": name, "streaming": streaming})
            assert ws.receive_json()["status"] == "ready"
            assert server.model_provider.models[name] is preloaded

            # Stay below the partial transcription threshold and flush on stop.
            ws.send_bytes(make_speech_audio(1.2).tobytes())
            ws.send_json({"action": "stop"})
            event = ws.receive_json()
            while event.get("type") == "delta":
                event = ws.receive_json()
            assert "error" not in event, event
            assert event["is_partial"] is False
            assert "text" in event


def test_add_missing_model(client, mock_model_provider):
    mock_model_provider.load_model.side_effect = _hf_repo_not_found("missing")
    response = client.post("/v1/models?model_name=missing")
    assert response.status_code == 404
    assert "missing" in response.json()["detail"]


@pytest.mark.parametrize("operation", ["preload", "voices"])
async def test_server_responds_during_model_lookup(
    operation, mock_model_provider, monkeypatch, tmp_path
):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def lookup(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)
        return tmp_path

    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://test"
    ) as client:
        if operation == "preload":
            mock_model_provider.load_model.side_effect = lookup
            request = client.post("/v1/models?model_name=probe")
        else:
            monkeypatch.setattr("huggingface_hub.snapshot_download", lookup)
            (tmp_path / "voices").mkdir()
            (tmp_path / "voices" / "sample.safetensors").touch()
            request = client.get("/v1/audio/voices?model=probe")

        pending = asyncio.create_task(request)
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert (await client.get("/")).status_code == 200
            assert not pending.done()
        finally:
            release.set()
            response = await pending
        assert response.status_code == 200
        if operation == "voices":
            assert response.json()["data"] == [{"id": "sample", "name": "sample"}]


def test_remove_model_success(client, mock_model_provider):
    # Test that the remove_model endpoint returns a 204 status code
    mock_model_provider.remove_model = AsyncMock(return_value=True)
    response = client.delete("/v1/models?model_name=test_model")
    assert response.status_code == 204
    mock_model_provider.remove_model.assert_called_once_with("test_model")


def test_remove_model_not_found(client, mock_model_provider):
    # Test that the remove_model endpoint returns a 404 status code
    mock_model_provider.remove_model = AsyncMock(return_value=False)
    response = client.delete("/v1/models?model_name=non_existent_model")
    assert response.status_code == 404
    assert response.json() == {"detail": "Model 'non_existent_model' not found"}
    mock_model_provider.remove_model.assert_called_once_with("non_existent_model")


def test_remove_model_with_quotes_in_name(client, mock_model_provider):
    # Test that the remove_model endpoint returns a 204 status code
    mock_model_provider.remove_model = AsyncMock(return_value=True)
    response = client.delete('/v1/models?model_name="test_model_quotes"')
    assert response.status_code == 204
    mock_model_provider.remove_model.assert_called_once_with("test_model_quotes")


class MockAudioResult:
    def __init__(self, audio_data, sample_rate):
        self.audio = audio_data
        self.sample_rate = sample_rate


def sync_mock_audio_stream_generator(input_text: str, **kwargs):
    sample_rate = 16000
    duration = 1
    frequency = 440
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    audio_data = 0.5 * np.sin(2 * np.pi * frequency * t)
    yield MockAudioResult(audio_data.astype(np.float32), sample_rate)


def test_tts_speech(client, mock_model_provider):
    # Test that the tts_speech endpoint returns a 200 status code
    mock_tts_model = MagicMock()
    mock_tts_model.generate = MagicMock(wraps=sync_mock_audio_stream_generator)

    mock_model_provider.load_model = MagicMock(return_value=mock_tts_model)

    payload = {"model": "test_tts_model", "input": "Hello world", "voice": "alloy"}
    response = client.post("/v1/audio/speech", json=payload)
    assert response.status_code == 200
    assert response.headers["content-type"].lower() == "audio/mp3"
    assert (
        response.headers["content-disposition"].lower()
        == "attachment; filename=speech.mp3"
    )

    mock_model_provider.load_model.assert_any_call("test_tts_model")
    mock_tts_model.generate.assert_called_once()

    args, kwargs = mock_tts_model.generate.call_args
    assert args[0] == payload["input"]
    assert kwargs.get("voice") == payload["voice"]

    try:
        audio_data, sample_rate = audio_read(io.BytesIO(response.content))
        assert sample_rate > 0
        assert len(audio_data) > 0
    except Exception as e:
        pytest.fail(f"Failed to read or validate MP3 content: {e}")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "model_type, options, expected_detail",
    [
        ("custom_voice", {"voice": "Vivian"}, "Use a Qwen3-TTS Base model"),
        ("voice_design", {"instruct": "Warm narrator"}, "Use a Qwen3-TTS Base model"),
        ("base", {"voice": "Vivian"}, "does not support 'voice'"),
        ("base", {"instruct": "Warm narrator"}, "does not support 'instruct'"),
        ("base", {"ref_audio": None}, "requires 'ref_audio'"),
        ("base", {"ref_text": ["Reference transcript"]}, "single reference"),
    ],
)
def test_tts_speech_rejects_invalid_qwen_clone_options(
    client, mock_model_provider, tmp_path, stream, model_type, options, expected_detail
):
    from mlx_audio.tts.models.qwen3_tts.qwen3_tts import Model

    model = Model.__new__(Model)
    model.config = SimpleNamespace(tts_model_type=model_type)
    model.generate_config = {}
    model.speech_tokenizer = None
    model._sample_rate = 24000
    mock_model_provider.load_model.return_value = model
    reference = tmp_path / "reference.wav"
    audio_write(reference, np.zeros(1600, dtype=np.int16), 16000)

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "qwen3_tts",
            "input": "Hello",
            "stream": stream,
            "ref_audio": str(reference),
            "ref_text": "Reference transcript",
            **options,
        },
    )

    assert response.status_code == 400
    assert expected_detail in response.json()["detail"]


def test_tts_speech_nonstream_bfloat16_audio(client, mock_model_provider):
    """A model emitting MLX bfloat16 audio must survive the non-stream path.

    np.concatenate cannot express bfloat16, so the endpoint casts chunks to
    float32 before combining them (the same promotion write() performs).
    """
    sample_rate = 16000
    t = np.arange(1600) / sample_rate
    audio = mx.array(0.5 * np.sin(2 * np.pi * 440 * t), dtype=mx.bfloat16)

    def generate(input_text: str, **kwargs):
        yield MockAudioResult(audio, sample_rate)

    mock_tts_model = MagicMock()
    mock_tts_model.generate = MagicMock(side_effect=generate)
    mock_model_provider.load_model = MagicMock(return_value=mock_tts_model)

    response = client.post(
        "/v1/audio/speech",
        json={
            "model": "test_tts_model",
            "input": "Hello world",
            "response_format": "wav",
        },
    )

    assert response.status_code == 200
    audio_data, rate = audio_read(io.BytesIO(response.content))
    assert rate == sample_rate
    assert np.abs(audio_data).max() > 0.1


def test_tts_speech_releases_buffer_cache_after_request(
    client, mock_model_provider, monkeypatch
):
    generated = threading.Event()
    cleared = threading.Event()

    def generate(input_text: str, **kwargs):
        generated.set()
        yield from sync_mock_audio_stream_generator(input_text, **kwargs)

    def clear_cache():
        if generated.is_set():
            cleared.set()

    mock_tts_model = MagicMock()
    mock_tts_model.generate = generate
    mock_model_provider.load_model = MagicMock(return_value=mock_tts_model)
    monkeypatch.setattr(mx, "clear_cache", clear_cache)

    response = client.post(
        "/v1/audio/speech", json={"model": "test_tts_model", "input": "Hello world"}
    )

    assert response.status_code == 200
    assert cleared.wait(timeout=5)


def _hf_repo_not_found(model_name: str) -> RepositoryNotFoundError:
    """Construct a RepositoryNotFoundError shaped like the real HF client raises."""
    request = httpx2.Request("GET", f"https://huggingface.co/api/models/{model_name}")
    response = httpx2.Response(404, request=request)
    return RepositoryNotFoundError(
        f"404 Client Error. Repository Not Found", response=response
    )


def test_tts_speech_bad_model_returns_404_not_silent_200(client, mock_model_provider):
    """Regression: bad model ids must surface as 4xx, not 200 OK with empty body.

    Before the pre-flight fix, ``StreamingResponse`` committed the response
    headers (200 OK) before the worker thread tried to load the model, so any
    HuggingFace failure ended up as a clean zero-byte body. The fix loads the
    model synchronously before returning the response.
    """

    def _raise(model_name):
        raise _hf_repo_not_found(model_name)

    mock_model_provider.load_model = MagicMock(side_effect=_raise)

    payload = {
        "model": "does-not-exist-on-hf",
        "input": "hi",
        "response_format": "wav",
    }
    response = client.post("/v1/audio/speech", json=payload)

    assert response.status_code == 404, (
        f"expected 404 for bad model, got {response.status_code} "
        f"(body length={len(response.content)})"
    )
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert "detail" in body
    assert "does-not-exist-on-hf" in body["detail"]


def test_tts_speech_load_failure_returns_500(client, mock_model_provider):
    """Non-HF load failures should surface as 500 with a JSON detail body."""

    def _raise(model_name):
        raise RuntimeError("checkpoint is corrupted")

    mock_model_provider.load_model = MagicMock(side_effect=_raise)

    payload = {"model": "some-model", "input": "hi", "response_format": "wav"}
    response = client.post("/v1/audio/speech", json=payload)

    assert response.status_code == 500
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert "detail" in body
    assert "some-model" in body["detail"]


@pytest.fixture
def speak(mock_model_provider):
    with TestClient(app, raise_server_exceptions=False) as client:

        def post(generate, stream, response_format="pcm"):
            mock_model_provider.load_model.return_value = SimpleNamespace(
                generate=generate
            )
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
        yield MockAudioResult(np.empty(0, dtype=np.float32), 24000)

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
            yield MockAudioResult(np.array(samples, dtype=np.int16), 24000)

    response = speak(generate, stream)
    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/pcm"
    assert (
        response.content == np.array([100, -200, 300, -400], dtype=np.int16).tobytes()
    )


def test_stt_transcriptions_bad_model_returns_404(client, mock_model_provider):
    """Same silent-200 hazard applies to the default ndjson streaming response."""

    def _raise(model_name):
        raise _hf_repo_not_found(model_name)

    mock_model_provider.load_model = MagicMock(side_effect=_raise)

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("test.mp3", _make_transcription_audio_buffer(), "audio/mp3")},
        data={"model": "does-not-exist-on-hf"},
    )

    assert response.status_code == 404, (
        f"expected 404 for bad model, got {response.status_code} "
        f"(body length={len(response.content)})"
    )
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert "detail" in body
    assert "does-not-exist-on-hf" in body["detail"]


@pytest.mark.parametrize("endpoint", ["transcriptions", "separations"])
async def test_server_responds_during_upload_decode(endpoint, monkeypatch):
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def decode(*args, **kwargs):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(timeout=5)
        raise ValueError("decode failed")

    monkeypatch.setattr("mlx_audio.server.audio_read", decode)
    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=app), base_url="http://test"
    ) as client:
        upload = asyncio.create_task(
            client.post(
                f"/v1/audio/{endpoint}",
                files={"file": ("clip.m4a", b"audio")},
                data={"model": "probe"},
            )
        )
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            assert (await client.get("/")).status_code == 200
            assert not upload.done()
        finally:
            release.set()
            with pytest.raises(ValueError, match="decode failed"):
                await upload


@pytest.mark.parametrize("kind", ["tts", "stt"])
def test_inference_uses_preflight_model_after_eviction(monkeypatch, model_cache, kind):
    provider, loader, _ = model_cache
    monkeypatch.setenv("MLX_AUDIO_MAX_LOADED_MODELS", "1")
    monkeypatch.setattr(server, "model_provider", provider)
    if kind == "tts":
        model = SimpleNamespace(generate=sync_mock_audio_stream_generator)
    else:
        model = SimpleNamespace(generate=lambda audio: {"text": "hello"})
    loader.side_effect = [model, object(), RuntimeError("unexpected reload")]

    # Force another model into the cache between preflight and inference.
    broker = server.get_inference_broker()
    submit = broker.submit

    def submit_with_eviction(**kwargs):
        if kwargs["endpoint_kind"] == kind:
            provider.load_model("B")
        return submit(**kwargs)

    monkeypatch.setattr(broker, "submit", submit_with_eviction)
    with TestClient(app, raise_server_exceptions=False) as client:
        if kind == "tts":
            response = client.post(
                "/v1/audio/speech",
                json={
                    "model": "A",
                    "input": "hi",
                    "stream": True,
                    "response_format": "wav",
                },
            )
            assert response.content.startswith(b"RIFF")
        else:
            response = client.post(
                "/v1/audio/transcriptions",
                files={
                    "file": (
                        "test.mp3",
                        _make_transcription_audio_buffer(),
                        "audio/mp3",
                    )
                },
                data={"model": "A", "stream": True},
            )
            assert response.json() == {"text": "hello"}
    assert response.status_code == 200
    assert loader.call_count == 2
    assert list(provider.models) == ["B"]


def test_stt_transcriptions(client, mock_model_provider):
    # Test that the stt_transcriptions endpoint returns a 200 status code
    mock_stt_model = MagicMock()
    mock_stt_model.generate = MagicMock(
        return_value={"text": "This is a test transcription."}
    )

    mock_model_provider.load_model = MagicMock(return_value=mock_stt_model)

    sample_rate = 16000
    duration = 1
    frequency = 440
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    audio_data = 0.5 * np.sin(2 * np.pi * frequency * t).astype(np.float32)

    buffer = io.BytesIO()
    audio_write(buffer, audio_data, sample_rate, format="mp3")
    buffer.seek(0)

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("test.mp3", buffer, "audio/mp3")},
        data={"model": "test_stt_model"},
    )

    assert response.status_code == 200
    assert response.json() == {"text": "This is a test transcription."}

    mock_model_provider.load_model.assert_any_call("test_stt_model")
    mock_stt_model.generate.assert_called_once()

    assert mock_stt_model.generate.call_args[0][0].startswith("/tmp/")


@pytest.mark.parametrize("filename", ["test.m4a", "test.aac", "test.caf", "test.mp4"])
def test_stt_transcriptions_accepts_non_writable_upload_extensions(
    client, mock_model_provider, filename
):
    mock_stt_model = MagicMock()
    mock_stt_model.generate = MagicMock(return_value={"text": "ok"})
    mock_model_provider.load_model = MagicMock(return_value=mock_stt_model)

    # Content sniffing lets WAV bytes isolate the upload filename.
    buffer = io.BytesIO()
    audio_write(buffer, np.zeros(1600, dtype=np.float32), 16000, format="wav")
    buffer.seek(0)

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": (filename, buffer, "application/octet-stream")},
        data={"model": "test_stt_model", "response_format": "json"},
    )

    assert response.status_code == 200, response.text
    tmp_path = mock_stt_model.generate.call_args[0][0]
    assert tmp_path.endswith(".wav")


# ---------------------------------------------------------------------------
# OpenAI-compatible response_format tests for /v1/audio/transcriptions
# ---------------------------------------------------------------------------


def _make_transcription_audio_buffer():
    """Build a tiny mp3 buffer suitable as the ``file`` upload field."""
    sample_rate = 16000
    duration = 1
    frequency = 440
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    audio_data = 0.5 * np.sin(2 * np.pi * frequency * t).astype(np.float32)
    buffer = io.BytesIO()
    audio_write(buffer, audio_data, sample_rate, format="mp3")
    buffer.seek(0)
    return buffer


def _post_transcription(
    client, mock_model_provider, mock_return, *, response_format, **fields
):
    mock_stt_model = MagicMock()
    mock_stt_model.generate = MagicMock(return_value=mock_return)
    mock_model_provider.load_model = MagicMock(return_value=mock_stt_model)

    return client.post(
        "/v1/audio/transcriptions",
        files={"file": ("test.mp3", _make_transcription_audio_buffer(), "audio/mp3")},
        data={"model": "test_stt_model", "response_format": response_format, **fields},
    )


@pytest.mark.parametrize("stream", [False, True])
def test_stt_seed_repeats_sampling(client, mock_model_provider, stream):
    def generate(audio, *, stream=False, temperature=0.0):
        assert temperature == 0.7

        def chunks():
            for _ in range(2):
                yield str(mx.random.randint(0, 2**24).item())

        return chunks() if stream else {"text": " ".join(chunks())}

    mock_model_provider.load_model.return_value = SimpleNamespace(generate=generate)
    data = {
        "model": "test_stt_model",
        "stream": str(stream),
        "response_format": "ndjson" if stream else "json",
        "temperature": "0.7",
    }

    def transcribe(seed=None):
        response = client.post(
            "/v1/audio/transcriptions",
            files={
                "file": ("test.mp3", _make_transcription_audio_buffer(), "audio/mp3")
            },
            data=data if seed is None else {**data, "seed": str(seed)},
        )
        assert response.status_code == 200, response.text
        if stream:
            rows = [json.loads(line) for line in response.text.splitlines()]
            assert len(rows) == 2
            return [row["text"] for row in rows]
        return response.json()["text"].split()

    first = transcribe(0)
    assert transcribe(1) != first
    transcribe()
    assert transcribe(0) == first


@pytest.mark.parametrize(
    "field, value",
    [
        ("seed", "-1"),
        ("seed", str(2**32)),
        ("seed", "0.5"),
        ("temperature", "-0.1"),
        ("temperature", "nan"),
        ("temperature", "inf"),
    ],
)
def test_stt_rejects_invalid_sampling_fields(client, mock_model_provider, field, value):
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("test.wav", b"", "audio/wav")},
        data={"model": "test_stt_model", field: value},
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"][0]["loc"] == ["body", field]
    mock_model_provider.load_model.assert_not_called()


def test_stt_transcriptions_response_format_text(client, mock_model_provider):
    """response_format=text returns plain text body with the transcript."""
    response = _post_transcription(
        client,
        mock_model_provider,
        {"text": "Hello world."},
        response_format="text",
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "Hello world."


def test_stt_transcriptions_response_format_json(client, mock_model_provider):
    """response_format=json returns the OpenAI minimal {"text": ...} shape."""
    response = _post_transcription(
        client,
        mock_model_provider,
        {"text": "Hello world."},
        response_format="json",
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == {"text": "Hello world."}


def test_stt_transcriptions_response_format_verbose_json(client, mock_model_provider):
    """response_format=verbose_json passes the full model payload through unchanged."""
    full_payload = {
        "text": "Hello world.",
        "language": "en",
        "segments": [
            {"id": 0, "text": "Hello", "start": 0.0, "end": 0.5},
            {"id": 1, "text": " world.", "start": 0.5, "end": 1.0},
        ],
    }
    response = _post_transcription(
        client,
        mock_model_provider,
        full_payload,
        response_format="verbose_json",
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert body["text"] == "Hello world."
    assert body["language"] == "en"
    assert [s["text"] for s in body["segments"]] == ["Hello", " world."]


def test_stt_transcriptions_default_format_preserves_ndjson(
    client, mock_model_provider
):
    """Without response_format, the legacy application/x-ndjson stream is preserved."""
    mock_stt_model = MagicMock()
    mock_stt_model.generate = MagicMock(return_value={"text": "hi"})
    mock_model_provider.load_model = MagicMock(return_value=mock_stt_model)

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("test.mp3", _make_transcription_audio_buffer(), "audio/mp3")},
        data={"model": "test_stt_model"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    # Each line in the body should be a JSON object.
    lines = [line for line in response.text.splitlines() if line.strip()]
    assert lines, "expected at least one ndjson line"
    import json as _json

    for line in lines:
        _json.loads(line)


# ---------------------------------------------------------------------------
# WebSocket realtime streaming tests
# ---------------------------------------------------------------------------


def make_speech_audio(duration_s, sample_rate=16000):
    """Create int16 audio that reliably triggers VAD speech detection."""
    t = np.linspace(0, duration_s, int(sample_rate * duration_s), endpoint=False)
    # 300 Hz sine wave at high amplitude triggers VAD as speech
    audio = (np.sin(2 * np.pi * 300 * t) * 25000).astype(np.int16)
    return audio


def make_silence_audio(duration_s, sample_rate=16000):
    """Create int16 audio of near-zero values that VAD classifies as silence."""
    return np.zeros(int(sample_rate * duration_s), dtype=np.int16)


def _make_streaming_generate(deltas):
    """Build a mock generate function with a ``stream`` parameter that yields deltas."""

    def generate(audio, *, stream=False, language=None, verbose=False, **kwargs):
        if stream:
            return iter(deltas)
        # Non-streaming fallback (shouldn't be called in streaming tests)
        return MagicMock(
            text="".join(str(d) for d in deltas), segments=None, language=None
        )

    return generate


def _make_non_streaming_generate(text):
    """Build a mock generate without a ``stream`` parameter (legacy models)."""

    def generate(audio, *, language=None, verbose=False, **kwargs):
        return MagicMock(text=text, segments=None, language=None)

    return generate


class MockChunk:
    """Structured streaming result with a .text attribute."""

    def __init__(self, text):
        self.text = text


def _trackable(fn):
    """Wrap fn to track calls while preserving signature for inspect.signature."""
    calls = []

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        calls.append((args, kwargs))
        return fn(*args, **kwargs)

    wrapper.call_args_list = calls
    return wrapper


def _ws_send_audio_and_collect(
    client, mock_model_provider, generate_fn, config_extra=None, sample_rate=16000
):
    """Connect WS, send config + 6s speech, stop, and return all messages."""
    mock_stt_model = MagicMock()
    mock_stt_model.generate = _trackable(generate_fn)
    mock_stt_model.sample_rate = 16000
    mock_model_provider.load_model = MagicMock(return_value=mock_stt_model)

    messages = []
    config = {"model": "test-model", "sample_rate": sample_rate}
    if config_extra:
        config.update(config_extra)
    with client.websocket_connect("/v1/audio/transcriptions/realtime") as ws:
        ws.send_json(config)
        assert ws.receive_json()["status"] == "ready"

        # 6s of speech exceeds initial_chunk_size (1.5s) and max_chunk_size (5s)
        speech = make_speech_audio(6.0, sample_rate=sample_rate)
        chunk_size = int(sample_rate * 0.3)  # 300ms chunks
        for i in range(0, len(speech), chunk_size):
            ws.send_bytes(speech[i : i + chunk_size].tobytes())

        ws.send_json({"action": "stop"})

        while True:
            try:
                messages.append(ws.receive_json())
            except Exception:
                break

    return messages, mock_stt_model


def test_realtime_ws_streaming_model_sends_deltas(client, mock_model_provider):
    """Streaming model yields string deltas → delta + complete messages."""
    gen_fn = _make_streaming_generate(["Hello", " world", "!"])
    messages, _ = _ws_send_audio_and_collect(client, mock_model_provider, gen_fn)

    # Find delta and complete messages
    deltas = [m for m in messages if m.get("type") == "delta"]
    completes = [m for m in messages if m.get("type") == "complete"]

    assert len(deltas) >= 1, f"Expected delta messages, got: {messages}"
    assert len(completes) >= 1, f"Expected complete message, got: {messages}"

    # Delta messages should have 'delta' field but no 'text' field (backward compat)
    for d in deltas:
        assert "delta" in d
        assert "text" not in d

    # Complete message should have all fields
    complete = completes[-1]
    assert "text" in complete
    assert "Hello" in complete["text"] and "world" in complete["text"]
    assert "is_partial" in complete


def test_realtime_ws_non_streaming_model_fallback(client, mock_model_provider):
    """Non-streaming model → legacy format messages (no type field)."""
    gen_fn = _make_non_streaming_generate("Transcribed text")
    messages, _ = _ws_send_audio_and_collect(client, mock_model_provider, gen_fn)

    # Should have at least one message with text
    text_msgs = [m for m in messages if "text" in m and "type" not in m]
    assert len(text_msgs) >= 1, f"Expected legacy text message, got: {messages}"
    # Final message should not be partial
    final = [m for m in text_msgs if not m.get("is_partial", True)]
    assert len(final) >= 1, f"Expected final non-partial message, got: {messages}"
    assert final[-1]["text"] == "Transcribed text"


def test_realtime_ws_streaming_structured_chunks(client, mock_model_provider):
    """Streaming model yields objects with .text attribute → delta messages."""
    chunks = [MockChunk("Hello"), MockChunk(" world")]
    gen_fn = _make_streaming_generate(chunks)
    messages, _ = _ws_send_audio_and_collect(client, mock_model_provider, gen_fn)

    deltas = [m for m in messages if m.get("type") == "delta"]
    completes = [m for m in messages if m.get("type") == "complete"]

    assert len(deltas) >= 1, f"Expected delta messages, got: {messages}"
    assert len(completes) >= 1, f"Expected complete message, got: {messages}"

    # Check that delta values come from .text attribute
    delta_texts = [d["delta"] for d in deltas]
    combined = "".join(delta_texts)
    assert "Hello" in combined


def test_realtime_ws_mx_array_pass(client, mock_model_provider):
    """Streaming models receive mx.array, not file paths."""
    gen_fn = _make_streaming_generate(["test"])
    _, mock_stt_model = _ws_send_audio_and_collect(client, mock_model_provider, gen_fn)

    # Check that generate was called with an mx.array (not a string path)
    tracked = mock_stt_model.generate
    assert len(tracked.call_args_list) > 0, "generate was never called"
    first_arg = tracked.call_args_list[0][0][
        0
    ]  # first call, positional args, first arg
    assert isinstance(first_arg, mx.array), f"Expected mx.array, got {type(first_arg)}"


def test_realtime_ws_mx_array_supports_bfloat16_cast(client, mock_model_provider):
    """Regression: models like Parakeet that cast to bfloat16 must receive mx.array."""

    def gen_fn(audio, *, stream=False, language=None, verbose=False, **kwargs):
        if stream:
            # Parakeet's stream_generate does this internally
            _ = audio.astype(mx.bfloat16)
            return iter(["ok"])
        return MagicMock(text="ok", segments=None, language=None)

    messages, _ = _ws_send_audio_and_collect(client, mock_model_provider, gen_fn)
    completes = [m for m in messages if m.get("type") == "complete"]
    assert len(completes) >= 1
    assert completes[0]["text"] == "ok"


def test_realtime_ws_streaming_disabled_fallback(client, mock_model_provider):
    """Streaming-capable model with streaming=false config falls back to legacy format."""
    gen_fn = _make_streaming_generate(["Hello", " world", "!"])
    messages, _ = _ws_send_audio_and_collect(
        client, mock_model_provider, gen_fn, config_extra={"streaming": False}
    )

    # Should have legacy-format messages (no 'type' field), not delta/complete
    deltas = [m for m in messages if m.get("type") == "delta"]
    completes = [m for m in messages if m.get("type") == "complete"]
    assert (
        len(deltas) == 0
    ), f"Expected no delta messages when streaming disabled, got: {deltas}"
    assert (
        len(completes) == 0
    ), f"Expected no complete messages when streaming disabled, got: {completes}"

    # Should have at least one legacy text message
    text_msgs = [m for m in messages if "text" in m and "type" not in m]
    assert len(text_msgs) >= 1, f"Expected legacy text message, got: {messages}"


def test_realtime_ws_declared_48k_reaches_model_at_16k(client, mock_model_provider):
    """48 kHz client audio reaches the model resampled to 16 kHz.

    First commit carries the 1.5 s initial buffer (72000 -> 24000 samples);
    the second flushes after the 5 s cap crossing on a 300 ms boundary
    (244800 -> 81600); the third carries the 0.9 s left at stop
    (43200 -> 14400).
    """
    gen_fn = _make_streaming_generate(["ok"])
    _, mock_stt_model = _ws_send_audio_and_collect(
        client, mock_model_provider, gen_fn, sample_rate=48000
    )

    tracked = mock_stt_model.generate
    assert len(tracked.call_args_list) == 3
    first_audio = tracked.call_args_list[0][0][0]
    second_audio = tracked.call_args_list[1][0][0]
    third_audio = tracked.call_args_list[2][0][0]
    assert isinstance(first_audio, mx.array)
    assert len(first_audio) == 24000
    assert len(second_audio) == 81600
    assert len(third_audio) == 14400


def _ws_send_and_stop(client, mock_model_provider, generate_fn, audio):
    """Connect WS, send audio in 300 ms chunks, stop, and return all messages."""
    mock_stt_model = MagicMock()
    mock_stt_model.generate = _trackable(generate_fn)
    mock_stt_model.sample_rate = 16000
    mock_model_provider.load_model = MagicMock(return_value=mock_stt_model)

    messages = []
    with client.websocket_connect("/v1/audio/transcriptions/realtime") as ws:
        ws.send_json({"model": "test-model", "sample_rate": 16000})
        assert ws.receive_json()["status"] == "ready"
        for i in range(0, len(audio), 4800):
            ws.send_bytes(audio[i : i + 4800].tobytes())
        ws.send_json({"action": "stop"})
        while True:
            try:
                messages.append(ws.receive_json())
            except Exception:
                break
    return messages, mock_stt_model.generate.call_args_list


def test_realtime_ws_stop_transcribes_buffered_speech(client, mock_model_provider):
    """Speech with no pause after it is transcribed when the client stops."""
    messages, calls = _ws_send_and_stop(
        client,
        mock_model_provider,
        _make_streaming_generate(["Hello", " world"]),
        make_speech_audio(1.2),
    )

    assert [m.get("delta") for m in messages[:-1]] == ["Hello", " world"]
    assert messages[-1]["type"] == "complete"
    assert messages[-1]["text"] == "Hello world"
    assert messages[-1]["is_partial"] is False
    assert len(calls) == 1
    assert len(calls[0][0][0]) == 19200


def test_realtime_ws_stop_transcribes_with_non_streaming_model(
    client, mock_model_provider
):
    messages, calls = _ws_send_and_stop(
        client,
        mock_model_provider,
        _make_non_streaming_generate("Hello world"),
        make_speech_audio(1.2),
    )

    assert len(calls) == 1
    assert [(m["text"], m["is_partial"]) for m in messages] == [("Hello world", False)]


def test_realtime_ws_stop_without_buffered_speech(client, mock_model_provider):
    messages, calls = _ws_send_and_stop(
        client,
        mock_model_provider,
        _make_streaming_generate(["Hello"]),
        make_silence_audio(1.2),
    )

    assert messages == []
    assert calls == []


@pytest.mark.parametrize("tail_is_speech", [False, True])
def test_realtime_ws_stop_after_final(client, mock_model_provider, tail_is_speech):
    # VAD can still flag silence as speech just after the 5.1s final.
    tail = make_speech_audio(0.3) if tail_is_speech else make_silence_audio(0.3)
    audio = np.concatenate([make_speech_audio(5.1), tail])
    messages, calls = _ws_send_and_stop(
        client, mock_model_provider, _make_streaming_generate(["ok"]), audio
    )

    expected_sizes = [24000, 81600, 4800] if tail_is_speech else [24000, 81600]
    assert [len(args[0]) for args, _ in calls] == expected_sizes
    completes = [m for m in messages if m["type"] == "complete"]
    assert [m["is_partial"] for m in completes] == (
        [True, False, False] if tail_is_speech else [True, False]
    )


def test_realtime_ws_stop_reports_transcription_error(client, mock_model_provider):
    def generate(audio, *, stream=False, language=None, verbose=False):
        raise RuntimeError("inference failed")

    messages, _ = _ws_send_and_stop(
        client, mock_model_provider, generate, make_speech_audio(1.2)
    )

    assert messages == [{"error": "inference failed", "status": "error"}]


@pytest.mark.parametrize("trailing_silence", [0.0, 0.3])
def test_realtime_ws_stop_does_not_retry_failed_final(
    client, mock_model_provider, trailing_silence
):
    def generate(audio, *, stream=False, language=None, verbose=False):
        if len(audio) == 24000:
            yield "partial"
            return
        yield "prefix"
        raise RuntimeError("decode failed")

    audio = np.concatenate(
        [make_speech_audio(5.1), make_silence_audio(trailing_silence)]
    )
    messages, calls = _ws_send_and_stop(client, mock_model_provider, generate, audio)

    assert [len(args[0]) for args, _ in calls] == [24000, 81600]
    assert messages[2:] == [
        {"type": "delta", "delta": "prefix"},
        {"error": "decode failed", "status": "error"},
    ]


def test_realtime_ws_new_speech_after_failed_final(client, mock_model_provider):
    def generate(audio, *, stream=False, language=None, verbose=False):
        if len(audio) == 81600:
            raise RuntimeError("decode failed")
        yield "ok"

    messages, calls = _ws_send_and_stop(
        client, mock_model_provider, generate, make_speech_audio(5.4)
    )

    assert [len(args[0]) for args, _ in calls] == [24000, 81600, 86400]
    assert messages[2] == {"error": "decode failed", "status": "error"}
    assert messages[-1]["type"] == "complete"
    assert messages[-1]["is_partial"] is False


class _RecordingWebSocket:
    def __init__(self):
        self.sent = []

    async def send_json(self, payload):
        self.sent.append(payload)


class _RecordingStreamingModel:
    def __init__(self, sample_rate=None, preprocessor_sample_rate=None):
        if sample_rate is not None:
            self.sample_rate = sample_rate
        if preprocessor_sample_rate is not None:
            self.preprocessor_config = SimpleNamespace(
                sample_rate=preprocessor_sample_rate
            )
        self.received = []

    def generate(self, audio, *, stream=False, language=None, verbose=False):
        self.received.append(audio)
        if stream:
            return iter(["ok"])
        return SimpleNamespace(text="ok", segments=None, language="en")


@pytest.mark.parametrize("declared_rate", [8000, 16000, 32000, 48000])
async def test_stream_transcription_resamples_to_default_rate(declared_rate):
    model = _RecordingStreamingModel()
    ws = _RecordingWebSocket()
    audio = np.full(declared_rate, 0.1, dtype=np.float32)

    await _stream_transcription(
        ws, model, audio, declared_rate, "en", is_partial=False, streaming=True
    )

    assert len(model.received) == 1
    assert isinstance(model.received[0], mx.array)
    assert len(model.received[0]) == 16000


async def test_stream_transcription_accepts_float_declared_rate():
    model = _RecordingStreamingModel()
    ws = _RecordingWebSocket()
    audio = np.full(48000, 0.1, dtype=np.float32)

    await _stream_transcription(
        ws, model, audio, 48000.0, "en", is_partial=False, streaming=True
    )

    assert len(model.received) == 1
    assert len(model.received[0]) == 16000


async def test_stream_transcription_bad_model_rate_falls_back():
    model = _RecordingStreamingModel(sample_rate="bogus")
    ws = _RecordingWebSocket()

    await _stream_transcription(
        ws, model, np.zeros(16000, dtype=np.float32), 16000, "en", False
    )

    assert len(model.received[0]) == 16000


async def test_stream_transcription_prefers_model_sample_rate():
    model = _RecordingStreamingModel(sample_rate=24000, preprocessor_sample_rate=22050)
    ws = _RecordingWebSocket()

    await _stream_transcription(
        ws, model, np.zeros(16000, dtype=np.float32), 16000, "en", False
    )

    assert len(model.received[0]) == 24000


async def test_stream_transcription_uses_preprocessor_config_rate():
    model = _RecordingStreamingModel(preprocessor_sample_rate=22050)
    ws = _RecordingWebSocket()

    await _stream_transcription(
        ws, model, np.zeros(16000, dtype=np.float32), 16000, "en", False
    )

    assert len(model.received[0]) == 22050


async def test_stream_transcription_equal_rate_no_resample(monkeypatch):
    spy = MagicMock(wraps=resample_audio)
    monkeypatch.setattr("mlx_audio.server.resample_audio", spy)
    model = _RecordingStreamingModel(sample_rate=16000)
    ws = _RecordingWebSocket()
    audio = np.linspace(-0.5, 0.5, 16000, dtype=np.float32)

    await _stream_transcription(
        ws, model, audio, 16000, "en", is_partial=False, streaming=True
    )

    spy.assert_not_called()
    assert np.array_equal(np.asarray(model.received[0]), audio)


async def test_stream_transcription_non_streaming_keeps_declared_rate(
    monkeypatch,
):
    written = {}

    def fake_write(path, array, rate, **kwargs):
        written["path"] = path
        written["rate"] = rate
        written["samples"] = len(array)

    monkeypatch.setattr("mlx_audio.server.audio_write", fake_write)

    model = _RecordingStreamingModel(sample_rate=16000)
    ws = _RecordingWebSocket()

    await _stream_transcription(
        ws,
        model,
        np.zeros(48000, dtype=np.float32),
        48000,
        "en",
        is_partial=False,
        streaming=False,
    )

    assert written["rate"] == 48000
    assert written["samples"] == 48000
    assert isinstance(model.received[0], str)
    message = ws.sent[0]
    assert "type" not in message
    assert message["text"] == "ok"
    assert message["is_partial"] is False


# --- /v1/realtime server-side VAD turn detection --------------------------


class _FakeStreamingSession:
    """Minimal streaming session: emits one delta once the audio is closed."""

    input_sample_rate = 16000

    def __init__(self):
        self._closed = False
        self._emitted = False

    def feed(self, samples):
        pass

    def close(self):
        self._closed = True

    def step(self, max_decode_tokens=4):
        if self._closed and not self._emitted:
            self._emitted = True
            return ["bonjour"]
        return []

    @property
    def done(self):
        return self._closed and self._emitted


class _FakeStreamingModel:
    def create_streaming_session(self, *, temperature=0.0, **kwargs):
        return _FakeStreamingSession()


class _CountingStreamingSession:
    """Streaming session that counts feed()/step() so a test can assert the
    transcription model is not run while there is no speech."""

    input_sample_rate = 16000

    def __init__(self):
        self.feed_calls = 0
        self.step_calls = 0
        self._closed = False

    def feed(self, samples):
        self.feed_calls += 1

    def close(self):
        self._closed = True

    def step(self, max_decode_tokens=4):
        self.step_calls += 1
        return []

    @property
    def done(self):
        return self._closed


class _CountingStreamingModel:
    def __init__(self, session):
        self._session = session

    def create_streaming_session(self, *, temperature=0.0, **kwargs):
        return self._session


class _RecordingRealtimeSession:
    input_sample_rate = 16000

    def __init__(self):
        self.feeds = []
        self.close_calls = 0
        self.operations = []
        self._emitted = False

    def feed(self, samples):
        self.feeds.append(np.array(samples, copy=True))
        self.operations.append("feed")

    def close(self):
        self.close_calls += 1
        self.operations.append("close")

    def step(self, max_decode_tokens=4):
        if self.close_calls and not self._emitted:
            self._emitted = True
            return ["done"]
        return []

    @property
    def done(self):
        return bool(self.close_calls and self._emitted)


class _RecordingRealtimeModel:
    def __init__(self, session):
        self._session = session

    def create_streaming_session(self, *, temperature=0.0, **kwargs):
        return self._session


class _FakeVadModel:
    """Returns a scripted speech probability per consumed 512-sample frame."""

    def __init__(self, probs):
        self._probs = probs

    def initial_state(self, sample_rate=16000):
        return {"i": 0}

    def feed(self, chunk, state, sample_rate=16000):
        i = state["i"]
        p = self._probs[i] if i < len(self._probs) else 0.0
        return mx.array([[p]]), {"i": i + 1}


def test_realtime_ws_server_vad_auto_commits(client, mock_model_provider, monkeypatch):
    """With server_vad the server detects end-of-speech, emits
    speech_started/stopped, auto-commits and returns the transcript — the
    client never sends input_audio_buffer.commit."""
    import base64

    from mlx_audio.realtime_vad import VAD_FRAME_SIZE

    mock_model_provider.load_model = MagicMock(return_value=_FakeStreamingModel())
    # Four speech frames, then silence — enough to open then close a turn.
    probs = [0.9] * 4 + [0.0] * 60
    monkeypatch.setattr(
        "mlx_audio.server._load_realtime_vad_model",
        lambda name: _FakeVadModel(probs),
    )

    with client.websocket_connect("/v1/realtime?model=fake-stt") as ws:
        assert ws.receive_json()["type"] == "session.created"

        ws.send_json(
            {
                "type": "session.update",
                "session": {
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 16000},
                            "turn_detection": {
                                "type": "server_vad",
                                "silence_duration_ms": 160,
                            },
                        }
                    }
                },
            }
        )
        updated = ws.receive_json()
        assert updated["type"] == "session.updated"
        assert (
            updated["session"]["audio"]["input"]["turn_detection"]["type"]
            == "server_vad"
        )

        pcm = np.zeros(VAD_FRAME_SIZE * 40, dtype=np.int16).tobytes()
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(pcm).decode(),
            }
        )

        events = []
        while True:
            evt = ws.receive_json()
            events.append(evt)
            if evt["type"] == ("conversation.item.input_audio_transcription.completed"):
                break

    types = [e["type"] for e in events]
    assert "input_audio_buffer.speech_started" in types
    assert "input_audio_buffer.speech_stopped" in types
    assert "input_audio_buffer.committed" in types
    # speech_started precedes speech_stopped.
    assert types.index("input_audio_buffer.speech_started") < types.index(
        "input_audio_buffer.speech_stopped"
    )
    assert events[-1]["transcript"] == "bonjour"


def _record_server_vad_turn(
    client, mock_model_provider, monkeypatch, probs, packets, prefix_padding_ms=300
):
    import base64

    session = _RecordingRealtimeSession()
    mock_model_provider.load_model = MagicMock(
        return_value=_RecordingRealtimeModel(session)
    )
    monkeypatch.setattr(
        "mlx_audio.server._load_realtime_vad_model",
        lambda name: _FakeVadModel(probs),
    )

    with client.websocket_connect("/v1/realtime?model=fake-stt") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json(
            {
                "type": "session.update",
                "session": {
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 16000},
                            "turn_detection": {
                                "type": "server_vad",
                                "prefix_padding_ms": prefix_padding_ms,
                                "silence_duration_ms": 160,
                            },
                        }
                    }
                },
            }
        )
        assert ws.receive_json()["type"] == "session.updated"
        for part in packets:
            ws.send_json(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(part.tobytes()).decode(),
                }
            )
        # The update acts as a barrier even if no turn was committed.
        ws.send_json({"type": "session.update", "session": {}})
        events = []
        while (evt := ws.receive_json())["type"] != "session.updated":
            assert evt["type"] != "error", evt
            events.append(evt["type"])

    assert "conversation.item.input_audio_transcription.completed" in events
    assert session.close_calls == 1
    assert session.feeds, "server_vad closed the turn without feeding the final audio"
    assert session.operations[-1] == "close"
    return np.concatenate(session.feeds)


def test_realtime_ws_server_vad_feeds_final_chunk_before_commit(
    client, mock_model_provider, monkeypatch
):
    """The append that triggers speech_stopped still contains the end of the
    utterance. It must reach the transcription session before close()."""
    from mlx_audio.realtime_vad import VAD_FRAME_SIZE

    probs = [0.9] * 4 + [0.0] * 5
    pcm16 = np.arange(len(probs) * VAD_FRAME_SIZE, dtype=np.int16)
    split = 4 * VAD_FRAME_SIZE - 100
    fed = _record_server_vad_turn(
        client, mock_model_provider, monkeypatch, probs, (pcm16[:split], pcm16[split:])
    )
    expected = pcm16.astype(np.float32) / 32768.0
    np.testing.assert_allclose(fed, expected, rtol=0, atol=1e-7)


@pytest.mark.parametrize(
    "silent_frames, packet_size, prefix_ms",
    [(4, 800, 20), (12, 640, 300), (4, 160, 0), (4, 512, 0)],
)
def test_realtime_ws_server_vad_preserves_preroll(
    client, mock_model_provider, monkeypatch, silent_frames, packet_size, prefix_ms
):
    """A split onset frame must not consume any of the requested lead-in."""
    from mlx_audio.realtime_vad import VAD_FRAME_SIZE, VAD_SAMPLE_RATE

    probs = [0.0] * silent_frames + [0.9] * 4 + [0.0] * 5
    pcm16 = np.arange(len(probs) * VAD_FRAME_SIZE, dtype=np.int16)
    packets = (pcm16[i : i + packet_size] for i in range(0, len(pcm16), packet_size))
    fed = _record_server_vad_turn(
        client, mock_model_provider, monkeypatch, probs, packets, prefix_ms
    )
    start = silent_frames * VAD_FRAME_SIZE - prefix_ms * VAD_SAMPLE_RATE // 1000
    np.testing.assert_array_equal(fed, pcm16[start:].astype(np.float32) / 32768.0)


@pytest.mark.parametrize(
    "packet_size, silence_frames", [(None, 7), (320, 5), (1948, 5)]
)
def test_realtime_ws_server_vad_separates_turns(
    client, mock_model_provider, monkeypatch, packet_size, silence_frames
):
    """Each turn gets its own audio even when packets split VAD frames."""
    import base64

    from mlx_audio.realtime_vad import VAD_FRAME_SIZE

    sessions = []

    class _MultiSessionModel:
        def create_streaming_session(self, *, temperature=0.0, **kwargs):
            session = _RecordingRealtimeSession()
            sessions.append(session)
            return session

    mock_model_provider.load_model = MagicMock(return_value=_MultiSessionModel())
    probs = [0.9] * 4 + [0.0] * silence_frames + [0.9] * 4 + [0.0] * 5
    monkeypatch.setattr(
        "mlx_audio.server._load_realtime_vad_model",
        lambda name: _FakeVadModel(probs),
    )

    frames = len(probs)
    pcm16 = np.arange(frames * VAD_FRAME_SIZE, dtype=np.int16)
    with client.websocket_connect("/v1/realtime?model=fake-stt") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json(
            {
                "type": "session.update",
                "session": {
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 16000},
                            "turn_detection": {
                                "type": "server_vad",
                                "silence_duration_ms": 160,
                            },
                        }
                    }
                },
            }
        )
        assert ws.receive_json()["type"] == "session.updated"
        size = packet_size or len(pcm16)
        for start in range(0, len(pcm16), size):
            packet = pcm16[start : start + size]
            ws.send_json(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(packet.tobytes()).decode(),
                }
            )
        completed = 0
        while completed < 2:
            evt = ws.receive_json()
            if evt["type"] == "conversation.item.input_audio_transcription.completed":
                completed += 1

    assert len(sessions) == 3
    assert sessions[0].feeds
    assert sessions[1].feeds
    first = np.concatenate(sessions[0].feeds)
    second = np.concatenate(sessions[1].feeds)
    expected = pcm16.astype(np.float32) / 32768.0
    np.testing.assert_allclose(first, expected[: 9 * VAD_FRAME_SIZE], rtol=0, atol=1e-7)
    np.testing.assert_allclose(
        second, expected[9 * VAD_FRAME_SIZE :], rtol=0, atol=1e-7
    )


def test_realtime_ws_server_vad_idle_during_silence(
    client, mock_model_provider, monkeypatch
):
    """With server_vad, pure silence must not run the transcription model at all:
    the model is never fed and step() is never called, so the GPU stays idle
    between turns. (The earlier code fed and decoded every appended chunk, so it
    was pinned at 100% even on silence.)"""
    import base64

    from mlx_audio.realtime_vad import VAD_FRAME_SIZE

    session = _CountingStreamingSession()
    mock_model_provider.load_model = MagicMock(
        return_value=_CountingStreamingModel(session)
    )
    # The VAD never crosses the threshold: this is a silent stream.
    monkeypatch.setattr(
        "mlx_audio.server._load_realtime_vad_model",
        lambda name: _FakeVadModel([0.0] * 400),
    )

    with client.websocket_connect("/v1/realtime?model=fake-stt") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json(
            {
                "type": "session.update",
                "session": {
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 16000},
                            "turn_detection": {
                                "type": "server_vad",
                                "silence_duration_ms": 160,
                            },
                        }
                    }
                },
            }
        )
        assert ws.receive_json()["type"] == "session.updated"

        pcm = np.zeros(VAD_FRAME_SIZE * 40, dtype=np.int16).tobytes()
        for _ in range(5):
            ws.send_json(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode(),
                }
            )

        # A no-op session.update echoes back only once the appends above have been
        # processed (WebSocket messages are ordered) — a barrier without forcing a
        # commit. It is also proof nothing leaked: any speech_started would arrive
        # before this echo and fail the assertion.
        ws.send_json({"type": "session.update", "session": {}})
        assert ws.receive_json()["type"] == "session.updated"

    assert session.step_calls == 0, "the transcription model decoded silence"
    assert session.feed_calls == 0, "the transcription model was fed silence"


@pytest.mark.parametrize(
    "invalid", [{"threshold": "0.7"}, {"prefix_padding_ms": 1e308}]
)
def test_realtime_ws_rejected_update_preserves_turn(
    client, mock_model_provider, monkeypatch, invalid
):
    import base64

    monkeypatch.delenv("MLX_AUDIO_REALTIME_MODEL", raising=False)
    mock_model_provider.load_model.return_value = _FakeStreamingModel()
    monkeypatch.setattr(
        "mlx_audio.server._load_realtime_vad_model", lambda _: _FakeVadModel([])
    )
    with client.websocket_connect("/v1/realtime?model=original") as ws:
        original = ws.receive_json()["session"]
        ws.send_json(
            {
                "type": "input_audio_buffer.append",
                "audio": base64.b64encode(bytes(1024)).decode(),
            }
        )
        item_id = ws.receive_json()["item"]["id"]
        ws.send_json(
            {
                "type": "session.update",
                "session": {
                    "model": "replacement",
                    "audio": {
                        "input": {
                            "format": {"type": "audio/pcm", "rate": 16000},
                            "turn_detection": {"type": "server_vad", **invalid},
                        }
                    },
                },
            }
        )
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "session.update", "session": {}})
        assert ws.receive_json()["session"] == original
        mock_model_provider.load_model.assert_called_once_with("original")

        ws.send_json({"type": "input_audio_buffer.commit"})
        committed = ws.receive_json()
        assert committed["type"] == "input_audio_buffer.committed"
        assert committed["item_id"] == item_id


def test_realtime_ws_rejects_semantic_vad(client, mock_model_provider):
    """semantic_vad is not implemented yet → the server replies with an error
    rather than silently ignoring the request."""
    mock_model_provider.load_model = MagicMock(return_value=_FakeStreamingModel())

    with client.websocket_connect("/v1/realtime?model=fake-stt") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json(
            {
                "type": "session.update",
                "session": {
                    "audio": {"input": {"turn_detection": {"type": "semantic_vad"}}}
                },
            }
        )
        evt = ws.receive_json()
        assert evt["type"] == "error"
        assert "semantic_vad" in evt["error"]["message"]


# ---------------------------------------------------------------------------
# word_timestamps form field tests
# ---------------------------------------------------------------------------


def test_transcription_request_word_timestamps_defaults():
    """TranscriptionRequest defaults word_timestamps=False, timestamp_granularities=None."""
    from mlx_audio.server import TranscriptionRequest

    req = TranscriptionRequest(model="test-model")
    assert req.word_timestamps is False
    assert req.timestamp_granularities is None


def test_transcription_request_word_timestamps_accepted():
    """TranscriptionRequest accepts word_timestamps=True."""
    from mlx_audio.server import TranscriptionRequest

    req = TranscriptionRequest(
        model="test-model", word_timestamps=True, timestamp_granularities="word"
    )
    assert req.word_timestamps is True
    assert req.timestamp_granularities == "word"


def test_stt_word_timestamps_passed_to_generate(client, mock_model_provider):
    """word_timestamps=true form field reaches stt_model.generate() as a kwarg.

    The STTExecutionAdapter allowlist (_STT_EXTRA_KWARGS) must pass word_timestamps
    through even when it isn't declared in the model's generate() signature.
    """
    captured_kwargs: dict = {}

    def mock_generate(path, **kwargs):
        captured_kwargs.update(kwargs)
        return {"text": "hello", "segments": [], "language": "en"}

    mock_stt_model = MagicMock()
    mock_stt_model.generate = mock_generate
    mock_model_provider.load_model = MagicMock(return_value=mock_stt_model)

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("test.mp3", _make_transcription_audio_buffer(), "audio/mp3")},
        data={
            "model": "test_stt_model",
            "response_format": "verbose_json",
            "word_timestamps": "true",
        },
    )

    assert response.status_code == 200
    assert captured_kwargs.get("word_timestamps") is True


def _post_transcription_capturing_kwargs(client, mock_model_provider, generate, data):
    """Serve ``generate`` as the STT model's generate() and return its kwargs."""
    captured_kwargs: dict = {}

    def capturing_generate(path, **kwargs):
        captured_kwargs.update(kwargs)
        return {"text": "hello"}

    # Expose the real generate() signature to the server's kwarg filter.
    capturing_generate.__signature__ = inspect.signature(generate)

    mock_stt_model = MagicMock()
    mock_stt_model.generate = capturing_generate
    mock_model_provider.load_model = MagicMock(return_value=mock_stt_model)

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("test.mp3", _make_transcription_audio_buffer(), "audio/mp3")},
        data={"model": "test_stt_model", "response_format": "json", **data},
    )
    assert response.status_code == 200
    return captured_kwargs


def test_stt_passes_explicit_seed_and_temperature(client, mock_model_provider):
    def generate(audio, *, seed=None, temperature=(0.0, 0.2)): ...

    assert (
        _post_transcription_capturing_kwargs(client, mock_model_provider, generate, {})
        == {}
    )
    received = _post_transcription_capturing_kwargs(
        client, mock_model_provider, generate, {"seed": "0", "temperature": "0"}
    )
    assert received == {"seed": 0, "temperature": 0.0}


def _generate_default_8192(audio, *, max_tokens: int = 8192, **kwargs): ...


def _generate_default_128(audio, *, max_tokens: int = 128, **kwargs): ...


def _generate_default_none(audio, *, max_tokens=None, **kwargs): ...


def _generate_without_max_tokens(audio, **kwargs): ...


@pytest.mark.parametrize(
    "generate, data, expected",
    [
        # The model's larger default applies when the client omits max_tokens.
        (_generate_default_8192, {}, 8192),
        # Models with a smaller (or no) default keep the previous 1024 floor.
        (_generate_default_128, {}, 1024),
        (_generate_default_none, {}, 1024),
        # An explicit client value always wins.
        (_generate_default_8192, {"max_tokens": "300"}, 300),
        (_generate_default_128, {"max_tokens": "64"}, 64),
    ],
    ids=["default-8192", "default-128", "default-none", "explicit-300", "explicit-64"],
)
def test_stt_max_tokens_default_reaches_generate(
    client, mock_model_provider, generate, data, expected
):
    """A request without max_tokens must not cap a long-audio model at 1024."""
    captured_kwargs = _post_transcription_capturing_kwargs(
        client, mock_model_provider, generate, data
    )
    assert captured_kwargs.get("max_tokens") == expected


def test_stt_max_tokens_not_passed_when_generate_lacks_it(client, mock_model_provider):
    captured_kwargs = _post_transcription_capturing_kwargs(
        client, mock_model_provider, _generate_without_max_tokens, {}
    )
    assert "max_tokens" not in captured_kwargs


def test_stt_prompt_passed_to_generate(client, mock_model_provider):
    """prompt form field reaches generate() for prompt-driven STT models (e.g. MOSS-Music)."""
    captured_kwargs: dict = {}

    def mock_generate(path, prompt=None, **kwargs):
        captured_kwargs["prompt"] = prompt
        return {"text": "C major"}

    mock_stt_model = MagicMock()
    mock_stt_model.generate = mock_generate
    mock_model_provider.load_model = MagicMock(return_value=mock_stt_model)

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("test.mp3", _make_transcription_audio_buffer(), "audio/mp3")},
        data={
            "model": "test_stt_model",
            "response_format": "json",
            "prompt": "What is the key of this music?",
        },
    )

    assert response.status_code == 200
    assert captured_kwargs["prompt"] == "What is the key of this music?"


def test_stt_prompt_dropped_for_models_without_prompt(client, mock_model_provider):
    """Models whose generate() does not declare prompt never receive it."""
    captured_kwargs: dict = {}

    def mock_generate(path, language=None, **kwargs):
        captured_kwargs.update(kwargs)
        return {"text": "hello"}

    mock_stt_model = MagicMock()
    mock_stt_model.generate = mock_generate
    mock_model_provider.load_model = MagicMock(return_value=mock_stt_model)

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("test.mp3", _make_transcription_audio_buffer(), "audio/mp3")},
        data={
            "model": "test_stt_model",
            "response_format": "json",
            "prompt": "ignored",
        },
    )

    assert response.status_code == 200
    assert "prompt" not in captured_kwargs


@pytest.mark.parametrize(
    "fields, align_words, granularity",
    [
        ({}, False, None),
        ({"timestamp_granularities[]": "word"}, True, "word"),
        ({"timestamp_granularities[]": ["word", "segment"]}, True, "word"),
        ({"timestamp_granularities[]": ["segment", "word"]}, True, "word"),
        ({"timestamp_granularities": "word"}, True, "word"),
        ({"timestamp_granularities": ["word", "segment"]}, True, "word"),
        ({"timestamp_granularities[]": "segment"}, False, "segment"),
        (
            {"timestamp_granularities[]": "segment", "word_timestamps": "true"},
            True,
            "segment",
        ),
    ],
)
def test_stt_timestamp_granularities_select_word_alignment(
    client, mock_model_provider, fields, align_words, granularity
):
    def generate(path, *, word_timestamps=False, timestamp_granularities=None):
        pass

    kwargs = _post_transcription_capturing_kwargs(
        client, mock_model_provider, generate, fields
    )
    assert kwargs["word_timestamps"] is align_words
    assert kwargs.get("timestamp_granularities") == granularity


def test_stt_verbose_word_granularity_preserves_segments(client, mock_model_provider):
    first = {"word": "Hello", "start": 0.0, "end": 0.5, "probability": 0.99}
    last = {"word": " world.", "start": 0.8, "end": 1.0}
    segments = [
        {"text": "Hello", "words": [first]},
        {"text": ""},
        {"text": " world.", "words": [last]},
    ]
    payload = {"text": "Hello world.", "segments": segments}
    response = _post_transcription(
        client,
        mock_model_provider,
        payload,
        response_format="verbose_json",
        **{"timestamp_granularities[]": ["word", "segment"]},
    )
    assert response.status_code == 200
    assert response.json() == {**payload, "words": [first, last]}


@pytest.mark.parametrize(
    "result",
    [
        {"text": "Hi", "segments": [{"text": "Hi"}]},
        {
            "text": "Hi",
            "language": "en",
            "words": [{"word": "Hi", "start": 0.0, "end": 0.3}],
        },
        {
            "text": "Hi",
            "segments": [{"text": "Hi", "words": []}],
            "words": [{"word": "Hi", "start": 0.0, "end": 0.3}],
        },
    ],
)
def test_stt_verbose_word_granularity_preserves_native_output(
    client, mock_model_provider, result
):
    response = _post_transcription(
        client,
        mock_model_provider,
        result,
        response_format="verbose_json",
        timestamp_granularities="word",
    )
    assert response.status_code == 200
    assert response.json() == result


def test_stt_word_timestamps_verbose_json_words_passthrough(
    client, mock_model_provider
):
    """verbose_json response includes words[] from the model when word_timestamps=True."""
    full_payload = {
        "text": "Hello world.",
        "language": "en",
        "segments": [
            {
                "id": 0,
                "text": "Hello world.",
                "start": 0.0,
                "end": 1.0,
                "words": [
                    {"word": "Hello", "start": 0.0, "end": 0.5, "probability": 0.99},
                    {"word": "world.", "start": 0.5, "end": 1.0, "probability": 0.98},
                ],
            }
        ],
    }

    mock_stt_model = MagicMock()
    mock_stt_model.generate = MagicMock(return_value=full_payload)
    mock_model_provider.load_model = MagicMock(return_value=mock_stt_model)

    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("test.mp3", _make_transcription_audio_buffer(), "audio/mp3")},
        data={
            "model": "test_stt_model",
            "response_format": "verbose_json",
            "word_timestamps": "true",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "Hello world."
    segments = body.get("segments", [])
    assert len(segments) == 1
    words = segments[0].get("words", [])
    assert len(words) == 2
    assert words[0]["word"] == "Hello"
    assert words[1]["word"] == "world."


class _FakeInferenceHandle:
    def __init__(self, chunks):
        self.result_queue = queue.Queue()
        for chunk in chunks:
            self.result_queue.put(chunk)
        self.cancelled = False

    def cancel(self):
        self.cancelled = True


def _http_scope(version="2.4"):
    return {"type": "http", "asgi": {"spec_version": version}}


@pytest.mark.parametrize("version", ["2.3", "2.4"])
async def test_disconnect_before_first_audio_cancels_inference(monkeypatch, version):
    waiting = asyncio.Event()
    broker = MagicMock()
    handle = broker.submit.return_value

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
        await response(_http_scope(version), disconnect, send)

    handle.cancel.assert_called_once()
    send.assert_not_awaited()


@pytest.mark.parametrize("version", ["2.3", "2.4"])
@pytest.mark.parametrize("after_first", [False, True])
async def test_disconnect_while_waiting_for_inference(
    monkeypatch, version, after_first
):
    chunks = [InferenceResultChunk(kind="data", payload=b"pcm")] if after_first else []
    handle = _FakeInferenceHandle(chunks)
    waiting = asyncio.Event()

    async def next_chunk(handle):
        if not handle.result_queue.empty():
            return handle.result_queue.get_nowait()
        waiting.set()
        await asyncio.Future()

    async def disconnect():
        await waiting.wait()
        return {"type": "http.disconnect"}

    monkeypatch.setattr(server, "_next_inference_chunk", next_chunk)
    response = _InferenceStreamingResponse(handle)
    receive = AsyncMock(side_effect=disconnect)
    send = AsyncMock()
    await asyncio.wait_for(response(_http_scope(version), receive, send), timeout=5)

    receive.assert_awaited_once()
    assert handle.cancelled
    assert send.await_args_list[0].args[0]["type"] == "http.response.start"
    bodies = [call.args[0]["body"] for call in send.await_args_list[1:]]
    assert bodies == ([b"pcm"] if after_first else [])


@pytest.mark.parametrize("stage", ["http.response.start", "http.response.body"])
@pytest.mark.parametrize(
    "version, error", [("2.3", BrokenPipeError), ("2.4", ClientDisconnect)]
)
async def test_failed_send_cancels_inference(stage, version, error):
    handle = _FakeInferenceHandle(
        [
            InferenceResultChunk(kind="data", payload=b"pcm"),
            InferenceResultChunk(kind="data", payload=b"more"),
            InferenceResultChunk(kind="done"),
        ]
    )
    response = _InferenceStreamingResponse(handle)

    async def send(message):
        if message["type"] == stage:
            raise BrokenPipeError()

    with pytest.raises(error):
        await response(_http_scope(version), asyncio.Event().wait, send)

    assert handle.cancelled
    assert await anext(response.body_iterator, None) is None


async def test_stream_inference_results_reports_ndjson_error():
    handle = _FakeInferenceHandle(
        [
            InferenceResultChunk(kind="data", payload='{"text": "hello"}\n'),
            InferenceResultChunk(kind="error", error=ValueError("processor missing")),
        ]
    )

    send = AsyncMock()
    response = _InferenceStreamingResponse(handle, ndjson_errors=True)
    await response(_http_scope(), asyncio.Event().wait, send)
    payloads = [call.args[0]["body"] for call in send.await_args_list[1:]]

    assert len(payloads) == 3 and payloads[-1] == b""
    assert payloads[0] == b'{"text": "hello"}\n'
    assert json.loads(payloads[1]) == {
        "error": {"message": "processor missing", "type": "ValueError"}
    }
    assert handle.cancelled


@pytest.mark.parametrize("error_type", [ValueError, FileNotFoundError])
async def test_stream_inference_results_reraises_error_by_default(error_type):
    error = error_type("processor missing")
    handle = _FakeInferenceHandle([InferenceResultChunk(kind="error", error=error)])

    response = _InferenceStreamingResponse(handle)
    with pytest.raises(error_type, match="processor missing") as exc_info:
        await response(_http_scope(), asyncio.Event().wait, AsyncMock())

    assert exc_info.value is error
    assert handle.cancelled


# ── Sampling defaults: omitted fields use the model's generation config ──

QWEN_GENERATE_CONFIG = {
    "temperature": 0.9,
    "top_p": 1.0,
    "top_k": 50,
    "repetition_penalty": 1.05,
    "max_new_tokens": 8192,
}
SERVER_SAMPLING_DEFAULTS = {
    "temperature": 0.7,
    "top_p": 0.95,
    "top_k": 40,
    "repetition_penalty": 1.0,
}


def _sampling_kwargs(kwargs):
    return {name: kwargs[name] for name in SERVER_SAMPLING_DEFAULTS}


def _tts_model_with_config(generate_config):
    model = MagicMock()
    model.generate = MagicMock(wraps=sync_mock_audio_stream_generator)
    model.generate_config = generate_config
    return model


def test_tts_speech_omitted_sampling_uses_model_generate_config(
    client, mock_model_provider
):
    model = _tts_model_with_config(dict(QWEN_GENERATE_CONFIG))
    mock_model_provider.load_model = MagicMock(return_value=model)

    payload = {"model": "qwen3_tts", "input": "Hello", "voice": "vivian"}
    response = client.post("/v1/audio/speech", json=payload)

    assert response.status_code == 200
    _, kwargs = model.generate.call_args
    assert _sampling_kwargs(kwargs) == {
        "temperature": 0.9,
        "top_p": 1.0,
        "top_k": 50,
        "repetition_penalty": 1.05,
    }
    assert kwargs["max_tokens"] == 8192


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("model_default", [512, None])
@pytest.mark.parametrize(
    "sent", [{}, {"max_tokens": None}, {"max_tokens": 17}, {"max_tokens": 0}]
)
def test_tts_speech_uses_model_token_default(
    client, mock_model_provider, stream, model_default, sent
):
    limits = []

    def generate(text, *, max_tokens=model_default, **kwargs):
        # None can select an input-dependent limit inside a model.
        limits.append(len(text) * 80 if max_tokens is None else max_tokens)
        yield MockAudioResult(np.zeros(160, dtype=np.float32), 16000)

    model = MagicMock(spec=["generate"])
    model.generate = MagicMock(wraps=generate)
    mock_model_provider.load_model = MagicMock(return_value=model)

    response = client.post(
        "/v1/audio/speech",
        json={"model": "test_tts", "input": "Hello", "stream": stream, **sent},
    )

    assert response.status_code == 200
    expected = sent.get("max_tokens")
    if expected is None:
        assert "max_tokens" not in model.generate.call_args.kwargs
        expected = 400 if model_default is None else model_default
    else:
        assert model.generate.call_args.kwargs["max_tokens"] == expected
    assert limits == [expected]


@pytest.mark.parametrize(
    "sent, expected",
    [
        (
            {"temperature": 0, "top_p": 0, "top_k": 0, "repetition_penalty": 1.0},
            {"temperature": 0, "top_p": 0, "top_k": 0, "repetition_penalty": 1.0},
        ),
        (
            {"top_k": 0},
            {"temperature": 0.9, "top_p": 1.0, "top_k": 0, "repetition_penalty": 1.05},
        ),
        (
            {"temperature": 0.7, "repetition_penalty": 1.2},
            {"temperature": 0.7, "top_p": 1.0, "top_k": 50, "repetition_penalty": 1.2},
        ),
    ],
)
def test_tts_speech_sent_sampling_overrides_generate_config(
    client, mock_model_provider, sent, expected
):
    model = _tts_model_with_config(dict(QWEN_GENERATE_CONFIG))
    mock_model_provider.load_model = MagicMock(return_value=model)

    payload = {"model": "qwen3_tts", "input": "Hello", **sent}
    response = client.post("/v1/audio/speech", json=payload)

    assert response.status_code == 200
    _, kwargs = model.generate.call_args
    assert _sampling_kwargs(kwargs) == expected


@pytest.mark.parametrize("generate_config", ["missing", None, {}, {"top_k": None}])
def test_tts_speech_without_generate_config_keeps_server_defaults(
    client, mock_model_provider, generate_config
):
    if generate_config == "missing":
        # spec= stops MagicMock from fabricating a generate_config attribute.
        model = MagicMock(spec=["generate"])
    else:
        model = MagicMock()
        model.generate_config = generate_config
    model.generate = MagicMock(wraps=sync_mock_audio_stream_generator)
    mock_model_provider.load_model = MagicMock(return_value=model)

    response = client.post(
        "/v1/audio/speech", json={"model": "other_tts", "input": "Hello"}
    )

    assert response.status_code == 200
    _, kwargs = model.generate.call_args
    assert _sampling_kwargs(kwargs) == SERVER_SAMPLING_DEFAULTS


def _tts_inference_request(model, **fields):
    from mlx_audio.server import SpeechRequest, SpeechTaskPayload
    from mlx_audio.server_inference import InferenceRequest

    return InferenceRequest(
        endpoint_kind="tts",
        model_name="qwen3_tts",
        payload=SpeechTaskPayload(
            request=SpeechRequest(model="qwen3_tts", input="Hello", **fields),
            loaded_model=model,
        ),
    )


@pytest.mark.parametrize("preserve_path", [True, False])
def test_serial_tts_reference_preprocessing(tmp_path, preserve_path):
    from mlx_audio.server import TTSExecutionAdapter

    path = str(tmp_path / "reference.wav")
    audio_write(path, np.zeros(1600, dtype=np.int16), 16000)
    model = SimpleNamespace(
        generate=MagicMock(wraps=sync_mock_audio_stream_generator),
        sample_rate=44100,
        preserve_ref_audio_path=preserve_path,
    )
    request = _tts_inference_request(model, ref_audio=path, response_format="wav")
    TTSExecutionAdapter().run_serial(request)
    reference = model.generate.call_args.kwargs["ref_audio"]
    if preserve_path:
        assert reference == path
    else:
        assert isinstance(reference, mx.array)
        assert reference.shape == (4410,)


@pytest.mark.parametrize("stream", [False, True])
def test_tts_speech_seed_repeats_audio(client, mock_model_provider, stream):
    def generate(input_text, **kwargs):
        assert "seed" not in kwargs
        for _ in range(2):
            samples = mx.random.uniform(low=-0.5, high=0.5, shape=(64,)).tolist()
            yield MockAudioResult(np.asarray(samples, dtype=np.float32), 16000)

    mock_model_provider.load_model.return_value = SimpleNamespace(generate=generate)
    payload = {
        "model": "test_tts_model",
        "input": "Hello",
        "response_format": "wav",
        "stream": stream,
    }

    def synthesize(seed):
        response = client.post("/v1/audio/speech", json={**payload, "seed": seed})
        assert response.status_code == 200
        assert response.content
        return response.content

    first = synthesize(0)
    assert synthesize(1) != first
    synthesize(None)
    assert synthesize(0) == first


def test_tts_speech_passes_seed_to_model_that_accepts_it(client, mock_model_provider):
    received_seeds = []

    def generate(input_text, *, seed=42, **kwargs):
        received_seeds.append(seed)
        yield MockAudioResult(np.zeros(64, dtype=np.float32), 16000)

    mock_model_provider.load_model.return_value = SimpleNamespace(generate=generate)
    payload = {"model": "test_tts_model", "input": "Hello", "response_format": "wav"}
    assert client.post("/v1/audio/speech", json=payload).status_code == 200
    response = client.post("/v1/audio/speech", json={**payload, "seed": 0})
    assert response.status_code == 200
    assert received_seeds == [42, 0]


@pytest.mark.parametrize("seed", [-1, 2**32, 0.5, True, "0"])
def test_tts_speech_rejects_invalid_seed(client, mock_model_provider, seed):
    response = client.post(
        "/v1/audio/speech",
        json={"model": "test_tts_model", "input": "Hello", "seed": seed},
    )
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "seed"]
    mock_model_provider.load_model.assert_not_called()


def test_tts_seeded_requests_bypass_both_batch_paths():
    from mlx_audio.server import TTSExecutionAdapter

    def batch_generate(texts): ...

    model = SimpleNamespace(
        batch_generate=batch_generate,
        create_tts_batch_session=MagicMock(),
    )
    adapter = TTSExecutionAdapter()
    for supports in (adapter.supports_batch, adapter.supports_continuous_batch):
        assert supports(_tts_inference_request(model))
        assert not supports(_tts_inference_request(model, seed=0))


@pytest.mark.parametrize("model_type", ["custom_voice", "base"])
def test_qwen_tts_only_batches_single_line_requests(model_type, tmp_path):
    from mlx_audio.server import TTSExecutionAdapter
    from mlx_audio.tts.models.qwen3_tts.qwen3_tts import Model

    model = Model.__new__(Model)
    model.config = SimpleNamespace(tts_model_type=model_type)
    model.speech_tokenizer = SimpleNamespace(has_encoder=True)
    if model_type == "base":
        reference = tmp_path / "reference.wav"
        audio_write(reference, np.zeros(1600, dtype=np.int16), 16000)
        request = _tts_inference_request(
            model, ref_audio=str(reference), ref_text="Reference"
        )
    else:
        request = _tts_inference_request(model, voice="Vivian")

    adapter = TTSExecutionAdapter()
    assert adapter.supports_batch(request)
    assert adapter.supports_continuous_batch(request) == (model_type == "custom_voice")

    for text in ("Hello!\nHow are you?", "   ", ""):
        request.payload.request.input = text
        assert not adapter.supports_batch(request)
        assert not adapter.supports_continuous_batch(request)


@pytest.mark.parametrize("kind", ["tts", "stt"])
@pytest.mark.parametrize("outcome", ["complete", "cancel", "error"])
def test_seeded_requests_restore_rng_after_generator_cleanup(
    outcome, kind, mock_model_provider
):
    from mlx_audio.server import (
        STTExecutionAdapter,
        TranscriptionRequest,
        TranscriptionTaskPayload,
        TTSExecutionAdapter,
    )
    from mlx_audio.server_inference import InferenceRequest

    initial_key = mx.random.state[0].tolist()
    _, cleanup_key = mx.random.split(mx.random.key(0))
    expected_cleanup_draw = mx.random.uniform(key=cleanup_key).item()
    cleanup_draws = []

    def generate(input_text, **kwargs):
        try:
            if outcome == "cancel":
                request.cancel_event.set()
            yield (
                MockAudioResult(np.zeros(64, dtype=np.float32), 16000)
                if kind == "tts"
                else "hello"
            )
            if outcome == "error":
                raise RuntimeError("generation failed")
        finally:
            cleanup_draws.append(mx.random.uniform().item())

    model = SimpleNamespace(generate=generate)
    if kind == "tts":
        request = _tts_inference_request(model, seed=0, response_format="wav")
        adapter = TTSExecutionAdapter()
    else:
        mock_model_provider.load_model.return_value = model
        request = InferenceRequest(
            endpoint_kind="stt",
            model_name="test_stt_model",
            payload=TranscriptionTaskPayload(
                request=TranscriptionRequest(
                    model="test_stt_model", seed=0, stream=True
                ),
                filename="test.wav",
                audio=np.zeros(64, dtype=np.float32),
                sample_rate=16000,
            ),
            stream=True,
        )
        adapter = STTExecutionAdapter()
    if outcome == "error":
        with pytest.raises(RuntimeError, match="generation failed"):
            adapter.run_serial(request)
    else:
        adapter.run_serial(request)

    assert cleanup_draws == [expected_cleanup_draw]
    assert mx.random.state[0].tolist() == initial_key


def test_tts_continuous_batch_options_use_generate_config():
    from mlx_audio.server import TTSExecutionAdapter

    adapter = TTSExecutionAdapter()
    model = _tts_model_with_config(dict(QWEN_GENERATE_CONFIG))

    options = adapter._build_batch_options(_tts_inference_request(model))
    assert options.max_tokens == 8192
    assert (
        options.temperature,
        options.top_p,
        options.top_k,
        options.repetition_penalty,
    ) == (0.9, 1.0, 50, 1.05)

    options = adapter._build_batch_options(
        _tts_inference_request(model, temperature=0.3)
    )
    assert (options.temperature, options.top_k) == (0.3, 50)

    plain = adapter._build_batch_options(_tts_inference_request(MagicMock()))
    assert (
        plain.temperature,
        plain.top_p,
        plain.top_k,
        plain.repetition_penalty,
    ) == (0.7, 0.95, 40, 1.0)


@pytest.mark.parametrize(
    "model_name, generate_config, model_default",
    [
        ("qwen3_tts", None, 2048),
        ("qwen3_tts", {"max_new_tokens": None}, 2048),
        ("qwen3_tts", {"max_new_tokens": 8192}, 8192),
        ("higgs_audio_v3", None, 2048),
    ],
)
@pytest.mark.parametrize(
    "sent", [{}, {"max_tokens": None}, {"max_tokens": 17}, {"max_tokens": 0}]
)
def test_tts_continuous_session_uses_model_token_default(
    model_name, generate_config, model_default, sent
):
    from mlx_audio.server import TTSExecutionAdapter

    if model_name == "qwen3_tts":
        from mlx_audio.tts.models.qwen3_tts.config import Qwen3TTSTalkerConfig
        from mlx_audio.tts.models.qwen3_tts.qwen3_tts import Model

        model = Model.__new__(Model)
        model.config = SimpleNamespace(talker_config=Qwen3TTSTalkerConfig())
        model.speech_tokenizer = object()
        model.generate_config = generate_config
    else:
        from mlx_audio.tts.models.higgs_audio_v3.model import Model

        model = Model.__new__(Model)

    adapter = TTSExecutionAdapter()
    request = _tts_inference_request(model, **sent)
    session = adapter.create_continuous_batch_session(request)

    expected = sent.get("max_tokens")
    if expected is None:
        expected = model_default
    assert session.model_session.options.max_tokens == expected


class _BatchTTSModel:
    sample_rate = 16000

    def __init__(self, generate_config):
        self.generate_config = generate_config
        self.batch_calls = []
        self.batch_token_limits = []

    def batch_generate(
        self,
        texts,
        voices=None,
        temperature=0.0,
        top_p=0.0,
        top_k=0,
        repetition_penalty=0.0,
        lang_code="auto",
        max_tokens=512,
        stream=False,
        verbose=False,
    ):
        self.batch_token_limits.append(max_tokens)
        self.batch_calls.append(
            {
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "repetition_penalty": repetition_penalty,
                "max_tokens": max_tokens,
            }
        )
        for idx, _ in enumerate(texts):
            result = MockAudioResult(np.zeros(160, dtype=np.float32), 16000)
            result.sequence_idx = idx
            yield result


def test_tts_run_batch_joins_bfloat16_chunks():
    from mlx_audio.server import TTSExecutionAdapter

    def batch_generate(texts):
        for level in (0.25, 0.5):
            for idx in range(len(texts)):
                audio = mx.full((8,), level if idx == 0 else -level, dtype=mx.bfloat16)
                yield SimpleNamespace(audio=audio, sample_rate=16000, sequence_idx=idx)

    model = SimpleNamespace(batch_generate=batch_generate)
    requests = [_tts_inference_request(model, response_format="pcm") for _ in range(2)]
    TTSExecutionAdapter().run_batch(requests)

    for request, sign in zip(requests, (1, -1)):
        chunk = request.result_queue.get_nowait()
        assert chunk.kind == "data"
        np.testing.assert_array_equal(
            np.frombuffer(chunk.payload, dtype=np.int16),
            sign * np.repeat([8191, 16383], 8),
        )
        assert request.result_queue.get_nowait().kind == "done"


def test_tts_run_batch_rejects_only_sequences_without_samples():
    samples = np.array([100, -200], dtype=np.int16)

    def batch_generate(texts):
        yield SimpleNamespace(audio=samples, sample_rate=16000, sequence_idx=1)
        for idx in range(len(texts)):
            yield SimpleNamespace(
                audio=mx.zeros((0,)), sample_rate=16000, sequence_idx=idx
            )

    model = SimpleNamespace(batch_generate=batch_generate)
    requests = [_tts_inference_request(model, response_format="pcm") for _ in range(2)]
    server.TTSExecutionAdapter().run_batch(requests)

    empty, valid = requests
    failure = empty.result_queue.get_nowait()
    assert failure.kind == "error"
    assert failure.error.status_code == 400
    assert failure.error.detail == "No audio generated"
    assert empty.result_queue.get_nowait().kind == "done"
    chunk = valid.result_queue.get_nowait()
    assert chunk.kind == "data"
    assert chunk.payload == samples.tobytes()
    assert valid.result_queue.get_nowait().kind == "done"


def test_tts_run_batch_uses_generate_config():
    from mlx_audio.server import TTSExecutionAdapter

    adapter = TTSExecutionAdapter()
    model = _BatchTTSModel(dict(QWEN_GENERATE_CONFIG))
    requests = [_tts_inference_request(model) for _ in range(2)]

    adapter.run_batch(requests)

    assert model.batch_calls == [
        {
            "temperature": 0.9,
            "top_p": 1.0,
            "top_k": 50,
            "repetition_penalty": 1.05,
            "max_tokens": 8192,
        }
    ]
    for request in requests:
        kinds = [request.result_queue.get_nowait().kind for _ in range(2)]
        assert kinds == ["data", "done"]


@pytest.mark.parametrize(
    "generate_config, sent, expected",
    [
        (None, {}, None),
        ({"temperature": 0.9}, {}, None),
        (None, {"max_tokens": 300}, 300),
        (dict(QWEN_GENERATE_CONFIG), {"max_tokens": 300}, 300),
    ],
)
def test_tts_speech_max_tokens_defaults_to_the_model(
    client, mock_model_provider, generate_config, sent, expected
):
    model = _tts_model_with_config(generate_config)
    mock_model_provider.load_model = MagicMock(return_value=model)

    payload = {"model": "other_tts", "input": "Hello", **sent}
    response = client.post("/v1/audio/speech", json=payload)

    assert response.status_code == 200
    _, kwargs = model.generate.call_args
    assert kwargs.get("max_tokens") == expected


@pytest.mark.parametrize("sent, expected", [({}, None), ({"lang_code": "de"}, "de")])
def test_tts_speech_forwards_lang_code_only_when_sent(
    client, mock_model_provider, sent, expected
):
    model = _tts_model_with_config(None)
    mock_model_provider.load_model = MagicMock(return_value=model)

    payload = {"model": "other_tts", "input": "Hello", **sent}
    response = client.post("/v1/audio/speech", json=payload)

    assert response.status_code == 200
    _, kwargs = model.generate.call_args
    assert kwargs.get("lang_code") == expected
    assert ("lang_code" in kwargs) == (expected is not None)


def test_tts_continuous_batch_options_lang_code():
    from mlx_audio.server import TTSExecutionAdapter
    from mlx_audio.tts.continuous import TTSBatchOptions

    adapter = TTSExecutionAdapter()
    model = MagicMock()

    omitted = adapter._build_batch_options(_tts_inference_request(model))
    assert omitted.lang_code == TTSBatchOptions().lang_code
    sent = adapter._build_batch_options(_tts_inference_request(model, lang_code="de"))
    assert sent.lang_code == "de"


def test_tts_continuous_batch_options_max_tokens():
    from mlx_audio.server import TTSExecutionAdapter
    from mlx_audio.tts.continuous import TTSBatchOptions

    adapter = TTSExecutionAdapter()
    qwen = _tts_model_with_config(dict(QWEN_GENERATE_CONFIG))

    options = adapter._build_batch_options(_tts_inference_request(qwen))
    assert options.max_tokens == 8192
    options = adapter._build_batch_options(_tts_inference_request(qwen, max_tokens=300))
    assert options.max_tokens == 300

    plain = adapter._build_batch_options(_tts_inference_request(MagicMock()))
    assert plain.max_tokens == TTSBatchOptions().max_tokens


def test_tts_run_batch_max_tokens():
    from mlx_audio.server import TTSExecutionAdapter

    adapter = TTSExecutionAdapter()

    model = _BatchTTSModel(None)
    adapter.run_batch([_tts_inference_request(model) for _ in range(2)])
    adapter.run_batch([_tts_inference_request(model, max_tokens=300) for _ in range(2)])

    assert [call["max_tokens"] for call in model.batch_calls] == [512, 300]


def test_tts_batch_key_separates_reloaded_instances_of_the_same_model():
    adapter = server.TTSExecutionAdapter()
    first = _tts_inference_request(_BatchTTSModel(None))
    reloaded = _tts_inference_request(_BatchTTSModel(None))

    for key in (adapter.batch_key, adapter.continuous_batch_key):
        assert key(first) != key(reloaded)


def test_tts_batch_key_separates_omitted_from_sent_sampling():
    from mlx_audio.server import TTSExecutionAdapter

    adapter = TTSExecutionAdapter()
    model = _tts_model_with_config(dict(QWEN_GENERATE_CONFIG))

    omitted = adapter.batch_key(_tts_inference_request(model))
    also_omitted = adapter.batch_key(_tts_inference_request(model))
    # Same raw value as the omitted default, but sent explicitly: it must not
    # share a batch with a request that resolves to the model's 0.9.
    sent_default = adapter.batch_key(_tts_inference_request(model, temperature=0.7))

    assert omitted == also_omitted
    assert omitted != sent_default
    hash(omitted)
    # Continuous sessions are keyed the same way.
    assert adapter.continuous_batch_key(
        _tts_inference_request(model)
    ) != adapter.continuous_batch_key(_tts_inference_request(model, temperature=0.7))


@pytest.mark.parametrize(
    "sent", [{}, {"max_tokens": None}, {"max_tokens": 17}, {"max_tokens": 0}]
)
def test_tts_run_batch_uses_model_token_default(sent):
    from mlx_audio.server import TTSExecutionAdapter

    adapter = TTSExecutionAdapter()
    model = _BatchTTSModel(None)
    requests = [_tts_inference_request(model, **sent) for _ in range(2)]

    adapter.run_batch(requests)

    expected = sent.get("max_tokens")
    assert model.batch_token_limits == [512 if expected is None else expected]


def test_tts_batch_key_separates_model_default_from_explicit_token_limit():
    from mlx_audio.server import TTSExecutionAdapter

    adapter = TTSExecutionAdapter()
    model = _tts_model_with_config(dict(QWEN_GENERATE_CONFIG))
    omitted = _tts_inference_request(model)
    null = _tts_inference_request(model, max_tokens=None)
    explicit = _tts_inference_request(model, max_tokens=1200)

    for key in (adapter.batch_key, adapter.continuous_batch_key):
        assert key(omitted) == key(null)
        assert key(omitted) != key(explicit)


def test_tts_speech_streaming_sends_nothing_for_an_empty_final_chunk(
    client, mock_model_provider
):
    def stream(empty_final: bool):
        def generate(input_text: str, **kwargs):
            yield from sync_mock_audio_stream_generator(input_text, **kwargs)
            if empty_final:
                yield MockAudioResult(np.zeros((0,), dtype=np.float32), 16000)

        model = MagicMock()
        model.generate = MagicMock(side_effect=generate)
        mock_model_provider.load_model = MagicMock(return_value=model)
        payload = {
            "model": "test_tts_model",
            "input": "Hello",
            "stream": True,
            "response_format": "wav",
        }
        response = client.post("/v1/audio/speech", json=payload)
        assert response.status_code == 200
        return response.content

    audio = stream(empty_final=False)
    # One second of 16 kHz 16-bit audio, so the comparison is not of two headers.
    assert len(audio) > 16000
    assert stream(empty_final=True) == audio


def test_tts_speech_streaming_uses_generate_config(client, mock_model_provider):
    model = _tts_model_with_config(dict(QWEN_GENERATE_CONFIG))
    mock_model_provider.load_model = MagicMock(return_value=model)

    payload = {"model": "qwen3_tts", "input": "Hello", "stream": True, "top_p": 0.5}
    response = client.post("/v1/audio/speech", json=payload)

    assert response.status_code == 200
    _, kwargs = model.generate.call_args
    assert kwargs["stream"] is True
    assert _sampling_kwargs(kwargs) == {
        "temperature": 0.9,
        "top_p": 0.5,
        "top_k": 50,
        "repetition_penalty": 1.05,
    }
