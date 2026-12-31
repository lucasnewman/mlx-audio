import json
import sys
from types import SimpleNamespace

import pytest

from mlx_audio.stt.generate import (
    format_timestamp,
    format_vtt_timestamp,
    generate_transcription,
    main,
    save_as_json,
    save_as_srt,
    save_as_vtt,
)
from mlx_audio.stt.models.base import STTOutput


class _UntimedModel:
    def generate(self, audio, *, verbose=False, generation_stream=None):
        if verbose:
            print("Model diagnostic")
        return STTOutput(text="hello")


@pytest.mark.parametrize("to_stdout", [False, True])
@pytest.mark.parametrize("verbose", [False, True])
def test_cli_writes_json_for_untimed_model(
    tmp_path, capsys, monkeypatch, to_stdout, verbose
):
    path = tmp_path / "transcript"
    argv = [
        "mlx_audio.stt.generate",
        "--audio",
        "ignored.wav",
        "--output-path",
        "-" if to_stdout else str(path),
        "--format",
        "json",
    ]
    if verbose:
        argv.append("--verbose")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        "mlx_audio.stt.generate.load_model", lambda model_path: _UntimedModel()
    )
    main()

    captured = capsys.readouterr()
    saved = captured.out if to_stdout else path.with_suffix(".json").read_text()
    diagnostics = captured.err if to_stdout else captured.out
    assert json.loads(saved) == {"text": "hello", "segments": []}
    assert ("Model diagnostic" in diagnostics) == verbose
    assert ("Processing time" in diagnostics) == verbose
    assert not path.with_suffix(".txt").exists()


@pytest.mark.parametrize("output_format", ["srt", "vtt"])
def test_cli_rejects_subtitles_for_untimed_model(tmp_path, output_format):
    with pytest.raises(ValueError, match="requires timestamps.*TXT or JSON"):
        generate_transcription(
            model=_UntimedModel(),
            audio="ignored.wav",
            output_path=str(tmp_path / "transcript"),
            format=output_format,
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "writer,extension", [(save_as_srt, "srt"), (save_as_vtt, "vtt")]
)
@pytest.mark.parametrize(
    "untimed",
    [
        {"text": "hello", "speaker_id": 1},
        {"text": "hello", "start": None, "end": None},
        {"text": "hello", "start": 0.0},
        {"text": "hello", "end": 1.0},
        {"text": "hello", "start": 0.0, "end": None},
        {"text": "hello", "start": None, "end": 1.0},
        {"text": "hello", "start": 0.0, "end": 0.0},
        {"text": "hello", "start": 1.0, "end": 1.0004},
        {"text": "hello", "start": 1.0, "end": 0.5},
        {"text": "hello", "start": -0.1, "end": 0.5},
        {"text": "hello", "start": float("nan"), "end": 0.5},
        {"text": "hello", "start": 1.0, "end": float("inf")},
    ],
)
def test_subtitles_reject_untimed_text_before_writing(
    tmp_path, capsys, writer, extension, untimed
):
    output = SimpleNamespace(
        text="timed hello",
        segments=[{"text": "timed", "start": 0.0, "end": 0.5}, untimed],
    )
    path = tmp_path / "transcript"
    target = path.with_suffix(f".{extension}")
    for existing in (False, True):
        if existing:
            target.write_text("keep this")
        with pytest.raises(ValueError, match="requires timestamps.*TXT or JSON"):
            writer(output, str(path))
        if existing:
            assert target.read_text() == "keep this"
        else:
            assert not target.exists()
    with pytest.raises(ValueError, match="requires timestamps"):
        writer(output, "-")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("writer", [save_as_srt, save_as_vtt])
def test_subtitles_check_sentence_intervals_before_writing(writer, capsys):
    output = SimpleNamespace(
        text="hello",
        sentences=[SimpleNamespace(text="hello", start=0.25, end=0.25)],
    )
    with pytest.raises(ValueError, match="requires timestamps"):
        writer(output, "-")
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("writer,sep", [(save_as_srt, ","), (save_as_vtt, ".")])
def test_complete_word_timing_can_replace_an_untimed_segment(writer, sep, capsys):
    output = STTOutput(
        text="hello",
        segments=[
            {
                "text": "hello",
                "words": [{"word": "hello", "start": 0.0, "end": 1.0}],
            }
        ],
    )
    writer(output, "-")
    assert capsys.readouterr().out.endswith(
        f"00:00:00{sep}000 --> 00:00:01{sep}000\nhello\n\n"
    )


@pytest.mark.parametrize("writer", [save_as_srt, save_as_vtt])
def test_subtitles_reject_transcript_without_segments(writer, tmp_path):
    with pytest.raises(ValueError, match="requires timestamps"):
        writer(SimpleNamespace(text="hello", segments=[]), str(tmp_path / "transcript"))


@pytest.mark.parametrize(
    "writer,extension,separator", [(save_as_srt, "srt", ","), (save_as_vtt, "vtt", ".")]
)
def test_subtitles_preserve_timed_text(writer, extension, separator, tmp_path):
    output = SimpleNamespace(
        text="hello",
        segments=[
            {"text": "", "speaker_id": 1},
            {"text": "hello", "start": 0.25, "end": 1.5},
            {"text": " ", "start": 1.5, "end": 1.5},
            {"text": "", "start": 1.5, "end": 1.5, "is_final": True},
        ],
    )
    path = tmp_path / "transcript"
    writer(output, str(path))
    header = "WEBVTT\n\n" if extension == "vtt" else ""
    assert path.with_suffix(f".{extension}").read_text() == (
        header + f"1\n00:00:00{separator}250 --> 00:00:01{separator}500\nhello\n\n"
    )


def test_vtt_preserves_literal_transcript_text(tmp_path):
    text = "Type <Enter> &amp; follow A --> B"
    output = STTOutput(text=text, segments=[{"text": text, "start": 0.0, "end": 1.0}])
    path = tmp_path / "transcript"
    save_as_vtt(output, str(path))

    assert path.with_suffix(".vtt").read_text() == (
        "WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\n"
        "Type &lt;Enter&gt; &amp;amp; follow A --&gt; B\n\n"
    )


@pytest.mark.parametrize(
    "writer,extension,expected",
    [(save_as_srt, "srt", ""), (save_as_vtt, "vtt", "WEBVTT\n\n")],
)
def test_silent_stream_produces_no_subtitle_cues(tmp_path, writer, extension, expected):
    output = STTOutput(
        text="",
        segments=[{"text": "", "start": 0.0, "end": 0.0, "is_final": True}],
    )
    path = tmp_path / "silent"
    writer(output, str(path))
    assert path.with_suffix(f".{extension}").read_text() == expected


@pytest.mark.parametrize(
    "writer,extension,separator", [(save_as_srt, "srt", ","), (save_as_vtt, "vtt", ".")]
)
@pytest.mark.parametrize(
    "extra_words",
    [
        [],
        [{"word": "four", "start": 1.4, "end": 1.4}],
        [{"word": "four", "start": 1.4, "end": 1.4001}],
        [{"word": "four", "start": 1.4, "end": None}],
        [{"word": "four", "start": 1.4, "end": float("inf")}],
    ],
    ids=["partial", "zero-duration", "rounds-to-zero", "missing-end", "infinite-end"],
)
def test_subtitles_use_one_timing_level_per_segment(
    writer, extension, separator, extra_words, tmp_path
):
    output = STTOutput(
        text="one two three four",
        segments=[
            {
                "text": "one two",
                "start": 0.0,
                "end": 1.0,
                "words": [
                    {"word": "one", "start": 0.0, "end": 0.4},
                    {"word": "two", "start": 0.5, "end": 1.0},
                ],
            },
            {
                "text": "three four",
                "start": 1.0,
                "end": 2.0,
                "words": [{"word": "three", "start": 1.0, "end": 1.4}, *extra_words],
            },
        ],
    )
    path = tmp_path / "transcript"
    writer(output, str(path))
    header = "WEBVTT\n\n" if extension == "vtt" else ""
    assert path.with_suffix(f".{extension}").read_text() == (
        header
        + f"1\n00:00:00{separator}000 --> 00:00:00{separator}400\none\n\n"
        + f"2\n00:00:00{separator}500 --> 00:00:01{separator}000\ntwo\n\n"
        + f"3\n00:00:01{separator}000 --> 00:00:02{separator}000\nthree four\n\n"
    )


def test_json_preserves_requested_token_scores(tmp_path):
    scores = {
        "token_ids": [4, 7],
        "token_logprobs": [-0.5, -1.5],
        "avg_logprob": -1.0,
        "min_logprob": -1.5,
    }
    output = STTOutput(text="Hi", segments=[{"text": "Hi", **scores}])
    path = tmp_path / "transcript"
    save_as_json(output, str(path))
    saved = json.loads(path.with_suffix(".json").read_text())
    assert saved["segments"] == output.segments


def test_json_preserves_alignment_diagnostics(tmp_path):
    output = STTOutput(
        text="hello",
        segments=[{"text": "hello", "start": 0.0, "end": 0.01, "words": []}],
        unaligned_words=[{"text": "hello", "index": 0}],
        alignment_error="Too few frames",
    )
    path = tmp_path / "transcript"
    save_as_json(output, str(path))
    saved = json.loads(path.with_suffix(".json").read_text())
    assert saved["unaligned_words"] == output.unaligned_words
    assert saved["alignment_error"] == output.alignment_error


def test_json_preserves_missing_null_and_numeric_timestamps(tmp_path):
    output = SimpleNamespace(
        text="one two three",
        segments=[
            {"text": "one", "speaker_id": 1},
            {"text": "two", "start": None, "end": None},
            {
                "text": "three",
                "start": 1.0,
                "end": 2.5,
                "words": [{"word": "three", "start": 1.0, "end": 2.5}],
            },
        ],
    )
    path = tmp_path / "transcript"
    save_as_json(output, str(path))
    saved = json.loads(path.with_suffix(".json").read_text())
    assert saved["text"] == output.text
    assert saved["segments"] == [
        output.segments[0],
        {**output.segments[1], "duration": None},
        {**output.segments[2], "duration": 1.5},
    ]


@pytest.mark.parametrize(
    "seconds,expected",
    [
        (0.0, "00:00:00,000"),
        (61.5, "00:01:01,500"),
        (3661.234, "01:01:01,234"),
        # Values that round up at a boundary must carry, not emit SS=60.
        (59.9996, "00:01:00,000"),
        (119.9999, "00:02:00,000"),
        (3599.9999, "01:00:00,000"),
    ],
)
def test_format_timestamp_carries_rounding_at_boundaries(seconds, expected):
    assert format_timestamp(seconds) == expected
    assert format_vtt_timestamp(seconds) == expected.replace(",", ".")
