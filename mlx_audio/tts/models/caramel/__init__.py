from .caramel import Model, ModelConfig, load_runtime_weights

load_source_weights = load_runtime_weights

__all__ = ["Model", "ModelConfig", "load_runtime_weights", "load_source_weights"]
