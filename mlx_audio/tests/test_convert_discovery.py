import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from mlx_audio import convert


@pytest.fixture(autouse=True)
def reset_discovery_caches(monkeypatch):
    monkeypatch.setattr(convert, "_model_types_cache", {})
    monkeypatch.setattr(convert, "_detection_hints_cache", {})


def test_detect_known_models_without_importing_model_packages():
    with patch.object(convert, "importlib") as imports:
        for path, identifier, domain, family in [
            ("checkpoint", "whisper", convert.Domain.STT, "whisper"),
            (
                "checkpoint",
                "higgs_multimodal_qwen3",
                convert.Domain.TTS,
                "higgs_audio_v3",
            ),
            (
                "microsoft/VibeVoice-ASR-Streaming-7B",
                "vibevoice",
                convert.Domain.STT,
                "vibevoice_asr",
            ),
            ("checkpoint", "parakeet_tdt", convert.Domain.STT, "parakeet"),
        ]:
            config = {"model_type": identifier}
            assert convert.detect_model_domain(config, Path(path)) == domain
            assert convert.get_model_type(config, Path(path), domain) == family
    imports.import_module.assert_not_called()


@pytest.mark.parametrize(
    "config, domain, family",
    [
        ({"fluid_speech": {}}, convert.Domain.STT, "fluid_speech"),
        (
            {"model_cfg": {"num_tfmamba": 30}, "stft_cfg": {}},
            convert.Domain.STS,
            "nemotron_reuse",
        ),
        ({"model": "caramel-2"}, convert.Domain.TTS, "caramel"),
        ({"flow_lm": {}, "mimi": {}}, convert.Domain.TTS, "pocket_tts"),
        ({"architecture": "Whisper"}, convert.Domain.STT, "whisper"),
        (
            {"architecture": "external", "name": "whisper"},
            convert.Domain.STT,
            "whisper",
        ),
    ],
)
def test_registry_identifiers_avoid_importing_unrelated_backends(
    config, domain, family
):
    # An inferred-key scan imports Orpheus, which needs SNAC weights even offline.
    path = Path("checkpoint")
    with patch.object(convert, "importlib") as imports:
        assert convert.detect_model_domain(config, path) == domain
        assert convert.get_model_type(config, path, domain) == family
    imports.import_module.assert_not_called()


def test_config_key_fallback_after_path_lookup(monkeypatch):
    @dataclass
    class Config:
        distinctive_field: int

    monkeypatch.setattr(
        convert,
        "get_model_types",
        lambda domain: {"whisper"} if domain == convert.Domain.STT else set(),
    )
    monkeypatch.setitem(
        sys.modules, "mlx_audio.stt.models.whisper", SimpleNamespace(ModelConfig=Config)
    )
    config = {"distinctive_field": 1}
    path = Path("checkpoint")
    domain = convert.detect_model_domain(config, path)
    assert domain == convert.Domain.STT
    assert convert.get_model_type(config, path, domain) == "whisper"


@pytest.mark.parametrize(
    "definition",
    [
        "DETECTION_HINTS = make_hints()",
        "DETECTION_HINTS = {}\nDETECTION_HINTS.update(make_hints())",
        "DETECTION_HINTS = hints = {}\nhints.update(make_hints())",
    ],
)
def test_dynamic_hints_fall_back_to_model_module(monkeypatch, tmp_path, definition):
    package = tmp_path / "tts" / "models" / "dynamic"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(definition)
    monkeypatch.setattr(convert, "__file__", str(tmp_path / "convert.py"))
    monkeypatch.setitem(
        sys.modules,
        "mlx_audio.tts.models.dynamic",
        SimpleNamespace(DETECTION_HINTS={"model_type_aliases": ["alias"]}),
    )
    assert convert._resolve_model_type("alias", convert.Domain.TTS) == "dynamic"


def test_detection_survives_missing_optional_dependencies(monkeypatch, tmp_path):
    monkeypatch.setattr(convert, "__file__", str(tmp_path / "convert.py"))
    for family, definition in [
        (
            "literal",
            'DETECTION_HINTS: dict = {"path_patterns": ["special-name"], '
            '"config_keys": ["distinctive_field"]}',
        ),
        ("dynamic", "DETECTION_HINTS = make_hints()"),
    ]:
        package = tmp_path / "tts" / "models" / family
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(definition)
        monkeypatch.setitem(sys.modules, f"mlx_audio.tts.models.{family}", None)

    domain = convert.Domain.TTS
    assert convert._match_by_path(Path("special-name")) == (domain, "literal")
    assert convert._match_by_path(Path("dynamic")) == (domain, "dynamic")
    assert convert.get_model_type({}, Path("special-name"), domain) == "literal"
    assert convert._match_by_config_keys({"distinctive_field": 1}) == (
        domain,
        "literal",
    )


def test_phonon_asr_still_resolves_by_name():
    path = Path("FermionResearch/Phonon-1")
    config = {"model_type": "phonon", "config_schema": "fermion.phonon/1"}
    domain = convert.detect_model_domain(config, path)
    assert domain == convert.Domain.STT
    assert convert.get_model_type(config, path, domain) == "phonon"
