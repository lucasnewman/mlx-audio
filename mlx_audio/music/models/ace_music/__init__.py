# Copyright © 2026 Neywa Labs Inc.

"""Native MLX text-to-music generation with ACE Music V1 Flash."""

from .ace_music import Model, load_runtime_weights
from .config import MODEL_ID, LoopConfig, ModelConfig, prepare_model_path

DETECTION_HINTS = {
    "model_type_aliases": {"ace-music-v1-flash"},
    "path_patterns": {"ace-music-v1-flash", "ace_music"},
}

__all__ = [
    "MODEL_ID",
    "LoopConfig",
    "Model",
    "ModelConfig",
    "prepare_model_path",
    "load_runtime_weights",
]
