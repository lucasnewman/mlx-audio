"""Hooks for the shared mlx_audio.convert entry point."""

from dataclasses import asdict
from pathlib import Path

from .config import ModelConfig


def prepare_config(config, model_path):
    if config.get("format") == "mtsidon":
        return asdict(ModelConfig.from_dict(config))
    return config


def write_model_card(destination, source, model_id, config):
    readme = Path(__file__).with_name("README.md").read_text()
    # Keep the upstream provenance and licenses in the model card. Use the
    # converted model ID (or local directory) in its runnable examples.
    source_id = "sarulab-speech/MT-Sidon"
    readme = readme.replace(f'load("{source_id}"', f'load("{model_id}"')
    readme = readme.replace(f"--model {source_id} ", f'--model "{model_id}" ')
    metadata = (
        "---\nlicense: cc-by-nc-4.0\nlibrary_name: mlx-audio\n"
        "pipeline_tag: audio-to-audio\ntags:\n- mlx\n- speech-separation\n"
        f"base_model: {source_id}\n---\n\n"
    )
    (Path(destination) / "README.md").write_text(metadata + readme)
