from mlx_audio.stt.generate import generate_transcription, parse_args
from mlx_audio.stt.models.base import STTOutput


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
