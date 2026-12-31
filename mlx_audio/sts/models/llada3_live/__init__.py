from .config import ModelConfig, load_runtime_weights
from .conversion import copy_supporting_files, prepare_config, write_model_card
from .model import Model
from .session import DuplexSession

DETECTION_HINTS = {"model_type_aliases": {"llada3_live_talker"}}

load_source_weights = load_runtime_weights

__all__ = [
    "DuplexSession",
    "Model",
    "ModelConfig",
    "copy_supporting_files",
    "load_runtime_weights",
    "load_source_weights",
    "prepare_config",
    "write_model_card",
]
