"""HunyuanVideo-Foley (Tencent) on MLX: sound for a silent video."""

from .hunyuanvideo_foley import Model, ModelConfig, load_runtime_weights

DETECTION_HINTS = {
    "path_patterns": {"hunyuanvideo-foley", "hunyuanvideo_foley"},
}

__all__ = ["Model", "ModelConfig", "load_runtime_weights"]
