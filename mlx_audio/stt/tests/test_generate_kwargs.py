import pytest

from mlx_audio.stt.generate import generate_transcription, parse_args
from mlx_audio.stt.models.base import STTOutput
from mlx_audio.stt.models.nemo.alignment import AlignedResult
from mlx_audio.stt.models.qwen3_asr.qwen3_asr import StreamingResult


def _run_cli(model, tmp_path, *options):
    args = parse_args(
        [
            "--audio",
            "ignored.wav",
            "--output-path",
            str(tmp_path / "transcript"),
            *options,
        ]
    )
    args.model = model
    return generate_transcription(**vars(args))


def test_cli_forwards_explicit_options_to_kwargs_model(tmp_path):
    class Model:
        def generate(self, audio, **kwargs):
            assert kwargs == {
                "language": "de",
                "text": "Hallo",
                "max_tokens": 8192,
                "beam_size": 5,
            }
            return STTOutput(text="Hallo")

    _run_cli(
        Model(),
        tmp_path,
        "--language",
        "de",
        "--text",
        "Hallo",
        "--max-tokens",
        "8192",
        "--gen-kwargs",
        '{"beam_size": 5}',
    )


def test_cli_defaults_only_apply_to_named_parameters(tmp_path):
    class Model:
        def generate(self, audio, chunk_duration=1.0, **kwargs):
            assert chunk_duration == 30.0
            assert kwargs == {}
            return STTOutput(text="hello")

    _run_cli(Model(), tmp_path)


@pytest.mark.parametrize(
    "transcript", [STTOutput(text="hello"), AlignedResult(text="hello", sentences=[])]
)
def test_cli_stream_preserves_complete_transcript(tmp_path, transcript):
    class Model:
        def generate(self, audio, **kwargs):
            return transcript

    result = _run_cli(Model(), tmp_path, "--stream")

    assert result is transcript
    assert (tmp_path / "transcript.txt").read_text() == "hello"


def test_cli_stream_through_kwargs_wrapper(tmp_path):
    class Wrapper:
        def generate(self, audio, **kwargs):
            assert kwargs == {"stream": True}
            yield StreamingResult(
                text="hello", is_final=True, start_time=0.0, end_time=1.0, language="en"
            )

    result = _run_cli(Wrapper(), tmp_path, "--stream")

    assert result.text == "hello"
    assert result.segments == [
        {"text": "hello", "start": 0.0, "end": 1.0, "is_final": True}
    ]


def test_generate_forwards_decode_options(tmp_path):
    class Model:
        def generate(self, audio, verbose=False, language=None, **decode_options):
            assert language == "de"
            assert decode_options == {"beam_size": 5, "patience": 1.5, "fp16": False}
            return STTOutput(text="Hallo")

    generate_transcription(
        model=Model(),
        audio="ignored.wav",
        output_path=str(tmp_path / "transcript"),
        language="de",
        prompt=None,
        beam_size=1,
        gen_kwargs={"beam_size": 5, "patience": 1.5, "fp16": False},
    )


def test_generate_filters_unsupported_options(tmp_path):
    class Model:
        def generate(self, audio, verbose=True):
            assert verbose is False
            return STTOutput(text="hello")

    generate_transcription(
        model=Model(),
        audio="ignored.wav",
        output_path=str(tmp_path / "transcript"),
        language="de",
        gen_kwargs={"beam_size": 5},
    )
