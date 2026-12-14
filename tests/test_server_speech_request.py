"""Regression tests for SpeechRequest voice-cloning fields (issue #1316).

fish_drama3.generate() accepts lists of reference audio/text (one entry per
speaker, selected with inline <|speaker:N|> tags), so the HTTP request schema
must accept lists too, not just single strings.
"""

from mlx_audio.server import SpeechRequest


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
