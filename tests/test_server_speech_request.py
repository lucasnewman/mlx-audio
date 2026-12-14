"""Regression tests for SpeechRequest voice-cloning fields (issue #1316).

fish_drama3.generate() accepts lists of reference audio/text (one entry per
speaker, selected with inline <|speaker:N|> tags), so the HTTP request schema
must accept lists too, not just single strings. The breeze TTS surfaces in the
mlx-serve ecosystem also take a base64 reference WAV in ref_audio, so base64
strings must resolve to audio instead of 400ing on the path check.
"""

from types import SimpleNamespace

import base64
import io

import numpy as np
import pytest
from fastapi import HTTPException

from mlx_audio.server import (
    SpeechRequest,
    _b64_payload,
    _ref_audio_is_b64,
    _resolve_ref_audio,
)


def test_speech_request_accepts_list_ref_audio_and_ref_text():
    request = SpeechRequest(
        model="fishaudio/drama-3",
        input="<|speaker:0|>Hello.<|speaker:1|>Hi there.",
        ref_audio=["ref0.wav", "ref1.wav"],
        ref_text=["First speaker line.", "Second speaker line."],
    )
    assert request.ref_audio == ["ref0.wav", "ref1.wav"]
    assert request.ref_text == ["First speaker line.", "Second speaker line."]


def test_speech_request_still_accepts_string_ref_audio_and_ref_text():
    request = SpeechRequest(
        model="fishaudio/drama-3",
        input="Hello.",
        ref_audio="ref.wav",
        ref_text="Reference line.",
    )
    assert request.ref_audio == "ref.wav"
    assert request.ref_text == "Reference line."


def test_speech_request_ref_fields_default_to_none():
    request = SpeechRequest(model="fishaudio/drama-3", input="Hello.")
    assert request.ref_audio is None
    assert request.ref_text is None


def _wav_bytes(sample_rate: int = 44100, samples: int = 64) -> bytes:
    """Minimal 16-bit mono WAV payload for base64 reference tests."""
    import wave

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(np.zeros(samples, dtype=np.int16).tobytes())
    return buffer.getvalue()


def _fake_model(sample_rate: int = 44100):
    return SimpleNamespace(sample_rate=sample_rate, model_type="fish_drama3")


def test_ref_audio_is_b64_detects_base64_but_not_paths():
    assert _ref_audio_is_b64(base64.b64encode(_wav_bytes()).decode()) is True
    assert _ref_audio_is_b64("/some/where/ref.wav") is False
    assert _ref_audio_is_b64("this is not base64!") is False


def test_resolve_ref_audio_decodes_base64_to_ndarray():
    raw = _wav_bytes()
    resolved = _resolve_ref_audio(_fake_model(), base64.b64encode(raw).decode())
    assert isinstance(resolved, np.ndarray)
    assert resolved.ndim >= 1
    assert resolved.shape[0] == 64


def test_resolve_ref_audio_passes_through_non_strings():
    assert _resolve_ref_audio(None, None) is None


def test_resolve_ref_audio_rejects_garbage_with_400():
    with pytest.raises(HTTPException) as exc_info:
        _resolve_ref_audio(None, "this is not base64!")
    assert exc_info.value.status_code == 400
    assert "Reference audio file not found" in exc_info.value.detail


def test_b64_payload_strips_data_uri_prefix():
    payload = base64.b64encode(_wav_bytes()).decode()
    assert _b64_payload(f"data:audio/wav;base64,{payload}") == payload
    assert _b64_payload(payload) == payload


def test_ref_audio_is_b64_accepts_data_uri_prefix():
    payload = base64.b64encode(_wav_bytes()).decode()
    assert _ref_audio_is_b64(f"data:audio/wav;base64,{payload}") is True


def test_resolve_ref_audio_decodes_data_uri_prefix():
    raw = _wav_bytes()
    prefixed = f"data:audio/wav;base64,{base64.b64encode(raw).decode()}"
    resolved = _resolve_ref_audio(_fake_model(), prefixed)
    assert isinstance(resolved, np.ndarray)
    assert resolved.shape[0] == 64


def test_resolve_ref_audio_resamples_wrong_rate_base64_to_model_rate():
    raw = _wav_bytes(sample_rate=16000, samples=64)
    resolved = _resolve_ref_audio(
        _fake_model(sample_rate=44100), base64.b64encode(raw).decode()
    )
    assert isinstance(resolved, np.ndarray)
    # 64 samples at 16 kHz -> ~176 samples at 44.1 kHz
    assert abs(resolved.shape[0] - 176) <= 2
