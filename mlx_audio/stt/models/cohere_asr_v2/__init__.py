import shutil
from pathlib import Path

import mlx.core as mx

from .cohere_asr_v2 import Model, ModelConfig


def load_source_weights(model_path):
    # fp8_scales.safetensors is calibration metadata, not model parameters.
    files = sorted(Path(model_path).glob("model*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No model safetensors found in {model_path}")
    weights = {}
    for path in files:
        weights.update(mx.load(str(path)))
    return weights


load_runtime_weights = load_source_weights


def copy_supporting_files(source, dest):
    source = Path(source)
    dest = Path(dest)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "processor_config.json",
        "generation_config.json",
        "chat_template.jinja",
        "README.md",
        "LICENSE",
    ):
        path = Path(source) / name
        if path.is_file():
            shutil.copy2(path, dest / name)
    alignment_tokenizer = source / "alignment_tokenizer"
    if alignment_tokenizer.is_dir():
        shutil.copytree(
            alignment_tokenizer, dest / "alignment_tokenizer", dirs_exist_ok=True
        )
