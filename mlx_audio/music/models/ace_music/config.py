# Copyright © 2026 Neywa Labs Inc.

"""Checkpoint layout and loop configuration for ACE Music V1 Flash."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from mlx_audio.tts.models.base import BaseModelArgs

MODEL_ID = "ACE-Music/ACE-Music-V1-Flash"
MODEL_TYPE = "ace-music-v1-flash"
DOWNLOAD_PATTERNS = [
    "config.json",
    "LICENSE*",
    "README.md",
    "lm/*",
    "dit/*",
    "decoder/*",
]


@dataclass
class ModelConfig(BaseModelArgs):
    model_type: str = "ace_music"
    model_path: str = ""
    weight_bits: int = 8
    loop_depth: int | None = None

    def __post_init__(self):
        if self.weight_bits not in (4, 8, 16):
            raise ValueError("weight_bits must be 4, 8 or 16")
        if self.loop_depth is not None and self.loop_depth not in (1, 2, 3):
            raise ValueError("loop_depth must be 1, 2 or 3")


@dataclass
class GenerationRequest:
    prompt: str
    lyrics: str = ""
    duration: float = 30.0
    seed: int = 0
    steps: int = 15
    guidance: float = 1.0
    generate_score: bool = False
    score: str | None = None
    language: str | None = None
    progress_callback: Callable[[str, int, int], None] | None = None

    def __post_init__(self):
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("A music description is required")
        if not math.isfinite(self.duration) or not 1 <= self.duration <= 600:
            raise ValueError("duration must be finite and between 1 and 600 seconds")
        if type(self.steps) is not int or self.steps <= 0:
            raise ValueError("steps must be a positive integer")
        if not math.isfinite(self.guidance) or self.guidance <= 0:
            raise ValueError("cfg_scale must be finite and positive")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")


MISSING_REFINER = (
    "The DiT checkpoint is missing the required refiner in layers 18–23. "
    "Download the complete ACE-Music/ACE-Music-V1-Flash dit/ directory."
)


@dataclass(frozen=True)
class LoopConfig:
    layout: tuple[int, int, int] = (8, 8, 8)
    depth: int = 2
    injection: str = "orthoinj"
    ortho_eps: float | None = 1e-6

    def __post_init__(self):
        if self.depth not in (1, 2, 3):
            raise ValueError("loop_depth must be 1, 2 or 3")
        if len(self.layout) != 3 or any(
            type(n) is not int or n <= 0 for n in self.layout
        ):
            raise ValueError("Loop layout must have three positive layer counts")
        if self.injection not in ("orthoinj", "additive"):
            raise ValueError(f"Unsupported loop injection: {self.injection}")
        if self.injection == "orthoinj" and (
            self.ortho_eps is None
            or not math.isfinite(self.ortho_eps)
            or self.ortho_eps <= 0
        ):
            raise ValueError("ortho_eps must be finite and positive")

    @classmethod
    def load(cls, directory, *, depth=None):
        data = json.loads((Path(directory) / "config.json").read_text())
        return cls(
            layout=tuple(data["layout"]),
            depth=data["depth"] if depth is None else depth,
            injection=data.get("injection", "additive"),
            ortho_eps=(
                data["ortho_eps"] if data.get("injection") == "orthoinj" else None
            ),
        )


def prepare_model_path(model_path, **kwargs):
    """Validate the native component layout before the shared loader constructs it."""
    path = Path(model_path).expanduser()
    config = json.loads((path / "config.json").read_text())
    if config.get("model") != MODEL_TYPE:
        raise ValueError(f"{path} is not an ACE Music V1 Flash checkpoint")
    required = (
        "lm/config.json",
        "lm/model.safetensors",
        "lm/loop/config.json",
        "lm/loop/weights.safetensors",
        "lm/tokenizer.json",
        "dit/config.json",
        "dit/weights.safetensors",
        "dit/tokenizer/tokenizer.json",
        "decoder/config.json",
        "decoder/weights.safetensors",
    )
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete ACE Music checkpoint: {', '.join(missing)}"
        )
    return path
