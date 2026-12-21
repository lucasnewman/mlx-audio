"""Voice-cloning references on /v1/audio/speech (issue #1316)."""

import base64
import io
import wave
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from mlx_audio.server import (
    SpeechRequest,
    SpeechTaskPayload,
    TTSExecutionAdapter,
    app,
    model_provider,
)
from mlx_audio.server_inference import InferenceRequest
from mlx_audio.tts.models.fish_drama3 import Model as Fish
from mlx_audio.utils import load_audio


def _wav_bytes(rate=16000, channels=1):
    """100 ms, with distinct left and right channels to catch channel selection."""
    samples = np.arange(rate // 10)
    pcm = np.stack([np.sin(samples * 0.1), np.cos(samples * 0.2)], axis=1)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes((pcm[:, :channels] * 10000).astype("<i2").tobytes())
    return buffer.getvalue()


def _inline(data, prefix=""):
    return prefix + base64.b64encode(data).decode()


@pytest.fixture
def model():
    result = SimpleNamespace(audio=np.zeros(128, dtype=np.float32), sample_rate=24000)
    model = SimpleNamespace(sample_rate=24000, generate=Mock(return_value=[result]))
    with patch.object(model_provider, "load_model", return_value=model):
        yield model


@pytest.fixture
def client():
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


def _speak(client, **fields):
    return client.post(
        "/v1/audio/speech",
        json={"model": "test", "input": "Hello", "response_format": "wav", **fields},
    )


def test_speech_request_ref_fields_default_to_none():
    request = SpeechRequest(model="test", input="Hello")
    assert request.ref_audio is None
    assert request.ref_text is None


@pytest.mark.parametrize(
    "invalid,detail",
    [
        ({"input": "   "}, "empty"),
        ({"voice": "Typo"}, "built-in voices"),
        ({"temperature": -1}, "temperature"),
    ],
)
def test_phonon_rejects_invalid_requests_before_batching(
    client, model, invalid, detail
):
    from mlx_audio.tts.models.pocket_tts import Model
    from mlx_audio.tts.models.pocket_tts.conditioners import VoiceNameConditioner

    phonon = Model.__new__(Model)
    phonon.temp, phonon.lsd_decode_steps = 0.8, 1
    phonon.noise_clamp, phonon.eos_threshold = None, 4
    phonon.flow_lm = SimpleNamespace(
        voice_name=VoiceNameConditioner(
            {"n_bins": 1, "dim": 4, "possible_values": ["Tilly"]}, 4
        )
    )
    phonon.generate = model.generate
    model_provider.load_model.return_value = phonon
    response = _speak(client, **invalid)
    assert response.status_code == 400
    assert detail in response.json()["detail"]
    model.generate.assert_not_called()
    assert _speak(client, voice="tilly").content.startswith(b"RIFF")


@pytest.mark.parametrize("prefix", ["", "data:audio/wav;base64,"])
@pytest.mark.parametrize("stream", [False, True])
def test_inline_reference_matches_file_for_qwen(
    client, model, tmp_path, prefix, stream
):
    raw = _wav_bytes()
    path = tmp_path / "reference.wav"
    path.write_bytes(raw)
    response = _speak(
        client, ref_audio=_inline(raw, prefix), ref_text="Hello", stream=stream
    )
    assert response.status_code == 200
    assert response.content.startswith(b"RIFF")
    ref = model.generate.call_args.kwargs["ref_audio"]
    # Qwen3-TTS Base passes the reference through load_audio a second time.
    assert isinstance(ref, mx.array)
    assert ref.dtype == mx.float32
    assert load_audio(ref, sample_rate=model.sample_rate) is ref
    np.testing.assert_array_equal(np.asarray(ref), np.asarray(load_audio(str(path))))


@pytest.mark.parametrize("rate", [16000, 44100])
def test_fish_mixed_references_match_file_preprocessing(client, model, tmp_path, rate):
    fish = Fish.__new__(Fish)
    fish.codec = SimpleNamespace(sample_rate=44100)
    fish._candidate_ids = mx.arange(16)
    fish.generate = model.generate
    model_provider.load_model.return_value = fish
    raw = _wav_bytes(rate, channels=2)
    path = tmp_path / "stereo.wav"
    path.write_bytes(raw)
    texts = ["<|speaker:0|> First.", "<|speaker:1|> Second."]
    response = _speak(
        client,
        input="<|speaker:0|> Hello. <|speaker:1|> Hi.",
        ref_audio=[str(path), _inline(raw, "data:audio/wav;base64,")],
        ref_text=texts,
    )
    assert response.status_code == 200
    assert response.content.startswith(b"RIFF")
    kwargs = model.generate.call_args.kwargs
    assert kwargs["ref_text"] == texts
    first, second = kwargs["ref_audio"]
    assert first == str(path)
    assert second.shape == (4410,)
    np.testing.assert_array_equal(fish._samples(first), fish._samples(second))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "audio,text,detail",
    [
        ("missing.wav", "Hi", "file not found"),
        ("this is not base64!", "Hi", "file not found"),
        ("dGVzdA==", "Hi", "ref_audio"),
        (_inline(b"RIFF0000WAVE"), "Hi", "ref_audio"),
        ("data:audio/wav;base64,!", "Hi", "ref_audio"),
        ("data:audio/wav;base64,dGVzdA==", "Hi", "ref_audio"),
        (["valid", "missing.wav"], ["Hi", "Hello"], "file not found"),
        (["valid", "dGVzdA=="], ["Hi", "Hello"], "ref_audio"),
        (["valid", "valid"], ["Hi"], "ref_text"),
        (["valid", "valid"], "Hi", "ref_text"),
        (["valid"], None, "ref_text"),
    ],
)
def test_invalid_references_fail_before_headers(
    client, model, stream, audio, text, detail
):
    model.requires_ref_text = Fish.requires_ref_text
    if isinstance(audio, list):
        audio = [_inline(_wav_bytes()) if item == "valid" else item for item in audio]
    response = _speak(client, ref_audio=audio, ref_text=text, stream=stream)
    assert response.status_code == 400
    assert detail in response.json()["detail"]
    model.generate.assert_not_called()


def test_inline_audio_is_decoded_once_without_optional_transcript(client, model):
    with patch("mlx_audio.tts.generate.load_audio", wraps=load_audio) as load:
        response = _speak(client, ref_audio=[_inline(_wav_bytes())])
    assert response.status_code == 200
    assert response.content.startswith(b"RIFF")
    load.assert_called_once()
    refs = model.generate.call_args.kwargs["ref_audio"]
    assert len(refs) == 1
    assert refs[0].shape == (2400,)


def test_new_reference_forms_bypass_model_batch_hooks(tmp_path):
    # Higgs Audio v3 accepts references in continuous batching. A list in its
    # session key used to terminate the shared inference worker.
    def batch_generate(texts, ref_audios, ref_texts): ...

    model = SimpleNamespace(
        batch_generate=batch_generate,
        create_tts_batch_session=Mock(),
        supports_tts_batch=Mock(return_value=True),
        supports_tts_continuous_batch=Mock(return_value=True),
    )
    path = tmp_path / "reference.wav"
    path.write_bytes(_wav_bytes())
    audio = str(path)
    adapter = TTSExecutionAdapter()

    def request_for(ref_audio, ref_text):
        speech = SpeechRequest(
            model="test", input="Hi", ref_audio=ref_audio, ref_text=ref_text
        )
        req = InferenceRequest(
            endpoint_kind="tts", model_name="test", payload=SpeechTaskPayload(speech)
        )
        setattr(req, adapter._REQUEST_MODEL_ATTR, model)
        return req

    for ref, text in [
        ([audio], "Hi"),
        (audio, ["Hi"]),
        ([audio], ["Hi"]),
        (_inline(path.read_bytes()), "Hi"),
        (_inline(path.read_bytes(), "data:audio/wav;base64,"), "Hi"),
    ]:
        request = request_for(ref, text)
        assert not adapter.supports_continuous_batch(request)
        assert not adapter.supports_batch(request)
        hash(adapter.continuous_batch_key(request))
    model.supports_tts_batch.assert_not_called()
    model.supports_tts_continuous_batch.assert_not_called()

    # Preserve supported shared-reference batching for ordinary file paths.
    request = request_for(audio, "Hi")
    assert adapter.supports_continuous_batch(request)
    assert adapter.supports_batch(request)
