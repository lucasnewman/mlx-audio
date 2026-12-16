"""Common Realtime1-Mini checkpoint layout and hybrid language backbone."""

from copy import deepcopy
from dataclasses import dataclass

import mlx.core as mx
from mlx import nn

from mlx_audio.lm.models.qwen3_5 import TextModel, TextModelArgs
from mlx_audio.utils import from_dict

from .encoder import SAMPLE_RATE, AudioConfig, AudioEncoder


@dataclass
class FishConfig:
    audio_encoder_config: AudioConfig
    text_config: dict

    @classmethod
    def from_dict(cls, params):
        return from_dict(cls, params)


class FishModel(nn.Module):
    sample_rate = SAMPLE_RATE

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.model_type = config.model_type
        self.audio_encoder = AudioEncoder(config.audio_encoder_config)
        args = TextModelArgs.from_dict(deepcopy(config.text_config))
        self.language_model = TextModel(args)

    def sanitize(self, weights):
        """Translate original Fish weights once. MLX checkpoints already use these names."""
        if "model.language_model.embed_tokens.weight" not in weights:
            return weights
        out = {}
        for key, value in weights.items():
            if key.startswith("audio_encoder."):
                if key.startswith("audio_encoder.conv2d") and key.endswith(".weight"):
                    value = value.transpose(0, 2, 3, 1)
            elif key.startswith("model.language_model."):
                key = key.replace("model.language_model.", "language_model.model.", 1)
                if key.endswith(".experts.gate_up_proj"):
                    prefix = key.removesuffix("experts.gate_up_proj") + "switch_mlp."
                    gate, up = mx.split(value, 2, axis=1)
                    out[prefix + "gate_proj.weight"] = mx.contiguous(gate)
                    out[prefix + "up_proj.weight"] = mx.contiguous(up)
                    continue
                if key.endswith(".experts.down_proj"):
                    key = key.replace(
                        ".experts.down_proj", ".switch_mlp.down_proj.weight"
                    )
            elif key == "lm_head.weight":
                key = "language_model.lm_head.weight"
            out[key] = value
        # Handles zero-centered RMSNorm, depthwise Conv1d and the optional
        # speculative head. Normal autoregressive inference needs no draft model.
        return self.language_model.sanitize(out)

    @staticmethod
    def model_quant_predicate(path, module):
        # Include router gates: checkpoints that quantize gates (e.g. 8-bit gates
        # with 4-bit experts) must load. apply_quantization() below the predicate
        # already decides per-layer via config overrides and stored scales, so
        # dense checkpoints (in-memory quantize path) keep gates dense.
        return path.startswith("language_model.")
