# SPDX-FileCopyrightText: Copyright 2026 Inworld AI
# SPDX-License-Identifier: Apache-2.0
# Adapted for MLX from inworld-ai/voice-isolator.
"""Architecture of an Inworld Voice Isolator checkpoint."""

from dataclasses import dataclass, fields

TRANSFORMER = "transformer"
MAMBA = "mamba"
BLOCK_TYPES = (TRANSFORMER, MAMBA)
EXCLUSIVE_AXES = ("both", "time", "band")
DEFAULT_BAND_PLAN = (
    (100, 1000),
    (250, 4000),
    (500, 8000),
    (1000, 16000),
    (2000, 24000),
)
# Fields a checkpoint's config carries for training only.
TRAINING_ONLY_FIELDS = frozenset(
    {
        "activation_checkpointing",
        "checkpoint_every",
        "attention_backend",
        "offline_mode_prob",
        "dual_distill",
        "hint_sha256",
        "hint_bf16",
        "grid_width",
        "grid_hidden",
        "grid_kernel",
        "grid_stride",
        "grid_heads",
        "grid_qk_channels",
        "grid_output",
        "grid_normalize_input",
        "decision_head",
    }
)
REQUIRED_VALUES = {
    "representation": "bands",
    "decoder_type": "complex_mask_residual",
    "hint_checkpoint": None,
}
# Keys the loader adds around the architecture.
LOADER_FIELDS = frozenset({"model_path", "quantization", "quantization_config"})


@dataclass
class ModelConfig:
    model_type: str = "voice_isolator"
    width: int = 320
    block_types: tuple = (
        TRANSFORMER,
        MAMBA,
        TRANSFORMER,
        MAMBA,
        TRANSFORMER,
        MAMBA,
        TRANSFORMER,
    )
    num_heads: int = 8
    n_fft: int = 2048
    hop_length: int = 480
    sample_rate: int = 48000
    band_plan: tuple = DEFAULT_BAND_PLAN
    correction_bound: float = 0.5
    chunk_seconds: float = 12.0
    overlap_seconds: float = 2.0
    exclusive_self_attention: bool = True
    exclusive_axes: str = "time"
    mamba_state: int = 16
    mamba_conv: int = 4
    mamba_expand: int = 2
    causal: bool = False
    lookahead_frames: int = 0
    lookahead_frames_choices: tuple = ()
    dual_mode: bool = False
    mode_film: bool = False
    attention_window_frames: int = 0
    offline_passes: int = 1

    def __post_init__(self):
        self.block_types = tuple(self.block_types)
        self.band_plan = tuple(tuple(pair) for pair in self.band_plan)
        self.lookahead_frames_choices = tuple(self.lookahead_frames_choices)
        if self.width < 1 or self.num_heads < 1 or self.width % (2 * self.num_heads):
            raise ValueError("width must be a positive multiple of twice num_heads")
        if not self.block_types or any(
            kind not in BLOCK_TYPES for kind in self.block_types
        ):
            raise ValueError(f"block_types must be drawn from {BLOCK_TYPES}")
        if (
            self.n_fft < 4
            or self.n_fft % 2
            or not 0 < self.hop_length <= self.n_fft // 2
        ):
            raise ValueError("n_fft must be even and hop_length within (0, n_fft / 2]")
        if self.exclusive_axes not in EXCLUSIVE_AXES:
            raise ValueError(f"exclusive_axes must be one of {EXCLUSIVE_AXES}")
        if not 0 < self.correction_bound < 1:
            raise ValueError("correction_bound must lie in (0, 1)")
        choices = self.lookahead_frames_choices
        if list(choices) != sorted(set(choices)) or (choices and choices[0] < 0):
            raise ValueError(
                "lookahead_frames_choices must be distinct, ascending and nonnegative"
            )
        if choices and self.lookahead_frames not in choices:
            raise ValueError("lookahead_frames must be one of lookahead_frames_choices")
        if (self.lookahead_frames > 0 or choices) and not (
            self.causal or self.dual_mode
        ):
            raise ValueError("A look-ahead needs a causal or dual-mode model")
        if self.dual_mode and (self.causal or not choices):
            raise ValueError("dual_mode needs a two-sided model and look-ahead choices")
        if self.mode_film and not choices:
            raise ValueError("mode_film needs lookahead_frames_choices")
        if self.attention_window_frames < 0 or (
            self.attention_window_frames and not self.causal
        ):
            raise ValueError("attention_window_frames needs a causal model")
        if self.offline_passes < 1 or (self.offline_passes > 1 and self.causal):
            raise ValueError("offline_passes above 1 needs a two-sided model")

    @classmethod
    def from_dict(cls, config):
        """Build the config, refusing architecture fields this port lacks."""
        names = {f.name for f in fields(cls)}
        for name, value in REQUIRED_VALUES.items():
            if config.get(name, value) != value:
                raise ValueError(
                    f"This port implements {name}={value!r}, not {config[name]!r}"
                )
        unknown = sorted(
            name
            for name, value in config.items()
            if name not in names | TRAINING_ONLY_FIELDS | LOADER_FIELDS
            and name not in REQUIRED_VALUES
            and value not in (0, False, None, "", [], {})
        )
        if unknown:
            raise ValueError(f"Unsupported Voice Isolator config fields: {unknown}")
        return cls(**{k: v for k, v in config.items() if k in names})

    @property
    def band_edges(self):
        """Bin ranges [start, end) of the bands, covering every bin once."""
        bins = self.n_fft // 2 + 1
        hz_per_bin = self.sample_rate / self.n_fft
        edges, start = [], 0
        for width_hz, upto_hz in self.band_plan:
            width = max(1, round(width_hz / hz_per_bin))
            upto = min(bins, round(upto_hz / hz_per_bin))
            while start < upto:
                end = min(start + width, upto)
                edges.append((start, end))
                start = end
        if start < bins:
            edges.append((start, bins))
        return edges

    @property
    def streams(self):
        """Whether the checkpoint has a causal streaming position."""
        return self.causal or self.dual_mode
