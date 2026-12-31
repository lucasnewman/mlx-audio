"""Configuration and weight discovery for the paired or standalone checkpoints."""

from dataclasses import dataclass
from pathlib import Path

from mlx_audio.utils import load_config, load_weights


@dataclass
class ModelConfig:
    thinker: dict | None = None
    talker: dict | None = None
    model_type: str = "llada3_live"

    @classmethod
    def from_dict(cls, config):
        if config.get("model_type") == "llada3_live_talker":
            return cls(talker=config)
        if "thinker_config" in config:
            return cls(thinker=config)
        if config.get("model_name") == "LLaDA3.0-Live":
            root = Path(config["model_path"])
            return cls(load_config(root / "thinker"), load_config(root / "talker"))
        return cls(config.get("thinker"), config.get("talker"))


def load_runtime_weights(model_path):
    if load_config(model_path).get("model_name") == "LLaDA3.0-Live":
        return {
            **load_weights(model_path / "thinker"),
            **load_weights(model_path / "talker"),
        }
    return load_weights(model_path)
