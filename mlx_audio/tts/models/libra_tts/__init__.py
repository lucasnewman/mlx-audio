from .config import ModelConfig
from .libra_tts import Model, copy_supporting_files

DETECTION_HINTS = {"model_type_aliases": {"libra-tts"}}

__all__ = ["Model", "ModelConfig", "copy_supporting_files"]
