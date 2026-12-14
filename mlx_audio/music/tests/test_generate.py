"""Tests for the music-specific generation interface."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import numpy as np
import pytest

from mlx_audio.music.generate import configure_parser, generate_music, main


def test_parser_exposes_only_music_generation_controls() -> None:
    parser = configure_parser()
    args = parser.parse_args(
        [
            "--model",
            "mlx-community/MiniMax-Music3-mxfp8",
            "--caption",
            "Warm acoustic pop",
            "--lyrics",
            "[verse]\nMorning light",
            "--duration",
            "30",
            "--steps",
            "20",
            "--seed",
            "7",
            "--output",
            "song.wav",
        ]
    )

    assert args.caption == "Warm acoustic pop"
    assert args.lyrics == "[verse]\nMorning light"
    assert args.duration == 30
    assert args.steps == 20
    assert args.seed == 7
    assert str(args.output) == "song.wav"

    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--model",
                "model",
                "--caption",
                "caption",
                "--lyrics",
                "[instrumental]",
                "--voice",
                "speaker",
            ]
        )


@patch("mlx_audio.music.generate.audio_write")
def test_generate_music_joins_results_and_writes_audio(mock_write, tmp_path) -> None:
    model = MagicMock()
    model.generate.return_value = [
        SimpleNamespace(audio=mx.array([[0.1, -0.1]]), sample_rate=44_100),
        SimpleNamespace(audio=mx.array([[0.2, -0.2]]), sample_rate=44_100),
    ]
    output = tmp_path / "nested" / "song.wav"

    result = generate_music(
        caption="Warm acoustic pop",
        lyrics="[verse]\nMorning light",
        model=model,
        duration=30,
        steps=20,
        seed=7,
        output_path=output,
        verbose=False,
    )

    assert result == output
    model.generate.assert_called_once_with(
        text="Warm acoustic pop",
        lyrics="[verse]\nMorning light",
        steps=20,
        seed=7,
        duration=30,
    )
    written_path, audio, sample_rate = mock_write.call_args.args
    assert written_path == output
    assert sample_rate == 44_100
    np.testing.assert_allclose(
        np.asarray(audio),
        np.array([[0.1, -0.1], [0.2, -0.2]], dtype=np.float32),
    )


@pytest.mark.parametrize(
    "options", [{}, {"weight_bits": None, "loop_depth": None, "metadata_output": None}]
)
def test_generate_music_omits_lyrics_and_steps_when_unset(tmp_path, options) -> None:
    model = MagicMock()
    model.generate.return_value = [
        SimpleNamespace(audio=mx.zeros((4, 2)), sample_rate=44_100)
    ]

    generate_music(
        caption="rain on a tin roof",
        lyrics=None,
        model=model,
        output_path=tmp_path / "rain.wav",
        verbose=False,
        **options,
    )

    model.generate.assert_called_once_with(text="rain on a tin roof", seed=0)


def test_main_passes_guidance_without_lyrics() -> None:
    with (
        patch(
            "sys.argv",
            [
                "generate.py",
                "--model",
                "model",
                "--caption",
                "caption",
                "--cfg-scale",
                "3.5",
                "--negative-prompt",
                "muffled",
            ],
        ),
        patch("mlx_audio.music.generate.generate_music") as mock_generate,
    ):
        main()

    kwargs = mock_generate.call_args.kwargs
    assert kwargs["lyrics"] is None
    assert kwargs["steps"] is None
    assert kwargs["cfg_scale"] == 3.5
    assert kwargs["negative_prompt"] == "muffled"


@pytest.mark.parametrize("verbose", [False, True])
def test_main_reads_lyrics_file(tmp_path, verbose) -> None:
    lyrics_path = tmp_path / "lyrics.txt"
    lyrics_path.write_text("[chorus]\nSing with me", encoding="utf-8")

    with (
        patch(
            "sys.argv",
            [
                "generate.py",
                "--model",
                "model",
                "--caption",
                "caption",
                "--lyrics-file",
                str(lyrics_path),
                *(["--verbose"] if verbose else []),
            ],
        ),
        patch("mlx_audio.music.generate.generate_music") as mock_generate,
    ):
        main()

    mock_generate.assert_called_once_with(
        caption="caption",
        lyrics="[chorus]\nSing with me",
        model="model",
        duration=None,
        steps=None,
        seed=0,
        output_path=configure_parser().get_default("output"),
        verbose=verbose,
        cfg_scale=1.0,
        negative_prompt=None,
    )


def test_ace_options_reach_loader_generation_and_metadata(tmp_path):
    import json

    model = MagicMock()
    model.generate.return_value = [
        SimpleNamespace(
            audio=mx.zeros((8, 2)),
            sample_rate=48_000,
            prompt={"seed": 7, "plan": "piano", "score": "X:1"},
        )
    ]
    metadata = tmp_path / "nested" / "song.json"
    with patch("mlx_audio.music.generate.load_model", return_value=model) as load:
        generate_music(
            caption="piano",
            lyrics="",
            model="ACE-Music/ACE-Music-V1-Flash",
            weight_bits=4,
            loop_depth=3,
            generate_score=True,
            language="en",
            seed=7,
            output_path=tmp_path / "song.wav",
            metadata_output=metadata,
            verbose=False,
        )
    load.assert_called_once_with(
        "ACE-Music/ACE-Music-V1-Flash", weight_bits=4, loop_depth=3
    )
    model.generate.assert_called_once_with(
        text="piano", lyrics="", seed=7, generate_score=True, language="en"
    )
    assert json.loads(metadata.read_text()) == model.generate.return_value[0].prompt


def test_cli_reads_ace_score_and_passes_load_options(tmp_path):
    score = tmp_path / "score.abc"
    score.write_text("X:1\nK:C\nCDEF|", encoding="utf-8")
    with (
        patch(
            "sys.argv",
            [
                "generate.py",
                "--model",
                "ACE-Music/ACE-Music-V1-Flash",
                "--caption",
                "piano",
                "--score-file",
                str(score),
                "--weight-bits",
                "4",
                "--loop-depth",
                "3",
            ],
        ),
        patch("mlx_audio.music.generate.generate_music") as generate,
    ):
        main()
    assert generate.call_args.kwargs["score"] == score.read_text()
    assert generate.call_args.kwargs["weight_bits"] == 4
    assert generate.call_args.kwargs["loop_depth"] == 3
