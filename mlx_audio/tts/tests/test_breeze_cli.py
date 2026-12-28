"""CPU-safe CLI and registry coverage for Breeze TTS 2."""

import re
import shlex

import pytest

from mlx_audio.registry import SUPPORTED_MODEL_TYPES
from mlx_audio.tts.generate import parse_args
from mlx_audio.tts.models.breeze_tts import Model
from mlx_audio.tts.utils import MODEL_REMAPPING, get_model_and_args
from mlx_audio.utils import get_model_category, get_model_name_parts


@pytest.mark.parametrize("alias", ["breeze", "breeze-tts", "breeze_tts"])
def test_breeze_registry_aliases_resolve_to_one_module(alias):
    module, model_type = get_model_and_args(
        alias, get_model_name_parts("BreezeBlue/breeze-tts-2")
    )

    assert model_type == "breeze_tts"
    assert module.Model is Model
    assert MODEL_REMAPPING[alias] == "breeze_tts"


def test_breeze_registry_advertises_all_aliases():
    assert {"breeze", "breeze-tts", "breeze_tts"} <= SUPPORTED_MODEL_TYPES["tts"]


def test_breeze_publisher_repository_is_classified_as_tts():
    parts = get_model_name_parts("BreezeBlue/breeze-tts-2")

    assert get_model_category("breeze", parts) == "tts"


def test_breeze_cli_aliases_match_underscore_flags(monkeypatch):
    def parse(flags):
        command = f"generate.py --model breeze --text Hi {flags}"
        monkeypatch.setattr("sys.argv", command.split())
        return parse_args()

    aliases = parse(
        "--instruction Warm --cfg-scale 4 --ref-audio a.wav --ref-text A "
        "--ref_audio b.wav --ref_text B"
    )

    assert aliases == parse(
        "--instruct Warm --cfg_scale 4 --ref_audio a.wav --ref_text A "
        "--ref_audio b.wav --ref_text B"
    )
    assert aliases.ref_audio == ["a.wav", "b.wav"]


@pytest.mark.parametrize(
    "document",
    ["docs/models/tts/breeze-tts.md", "mlx_audio/tts/models/breeze_tts/README.md"],
)
def test_breeze_documented_commands_parse(pytestconfig, monkeypatch, document):
    markdown = (pytestconfig.rootpath / document).read_text(encoding="utf-8")
    commands = re.findall(
        r"```bash\s+(mlx_audio\.tts\.generate\b.*?)```", markdown, re.S
    )

    assert commands
    for command in commands:
        monkeypatch.setattr("sys.argv", shlex.split(command.replace("\\\n", "")))
        assert parse_args().model == "mlx-community/Breeze-TTS-2-mlx"
