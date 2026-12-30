# Copyright (c) 2026 Prince Canuma and contributors (https://github.com/Blaizzy/mlx-audio)
# Adapted from Meta FAIR Stem Fission (MIT License): https://github.com/facebookresearch/stem-fission

"""Configuration and released model presets for Meta FAIR Stem Fission."""

from dataclasses import asdict, dataclass, field
from typing import Optional

ENCODER_SAMPLE_RATE = 24000
ENCODER_N_FFT = 1024
ENCODER_HOP_LENGTH = 240
ENCODER_N_MELS = 128
ENCODER_MEL_MEAN = -4.089994845986366
ENCODER_MEL_STD = 2.0242277159094813
ENCODER_PATCH_SIZE = (4, 16)
ENCODER_PATCHES_PER_STEP = ENCODER_N_MELS // ENCODER_PATCH_SIZE[1]
ENCODER_STEP_LENGTH = ENCODER_PATCH_SIZE[0] * ENCODER_HOP_LENGTH
ENCODER_POOLED_DIM = 128
ENCODER_FEATURE_DIM = ENCODER_PATCHES_PER_STEP * ENCODER_POOLED_DIM

SAMPLE_RATE = 44100
CHANNELS = 2
N_FFT = 2048
HOP_LENGTH = 441
N_FREQS = N_FFT // 2 + 1
HEAD_DIM = 64
CHUNK_LENGTH = 8 * SAMPLE_RATE

# Refinement passes per chunk and number of chunks covering each sample.
QUALITY: dict[str, tuple[int, int]] = {
    "medium": (1, 2),
    "high": (3, 2),
    "highest": (3, 4),
}

HF_REPO_ID = "facebook/stem-fission"


@dataclass
class EncoderConfig:
    dim: int
    depth: int
    heads: int = 16
    loudest_channel: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "EncoderConfig":
        return cls(**data)


@dataclass
class SeparatorConfig:
    stems: int
    dim: int
    heads: int
    bands: int
    spectral_dim: int
    spectral_heads: int
    feature_layers: int
    feature_dim: int = 1024
    refinement_passes: int = 0
    strides: tuple[int, ...] = (1,) * 8
    conv_kernel: int = 0
    value_gain: bool = False
    band_bias: bool = False

    def __post_init__(self) -> None:
        self.strides = tuple(self.strides)

    @classmethod
    def from_dict(cls, data: dict) -> "SeparatorConfig":
        return cls(**data)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata describing an official released Stem Fission model variant."""

    name: str
    stems: tuple[str, ...]
    encoder: EncoderConfig
    encoder_weights: str
    separator: SeparatorConfig
    separator_weights: dict[tuple[str, ...], str]
    residual: Optional[str] = None
    extend_edges: bool = True
    default_quality: str = "highest"


MODELS: dict[str, ModelSpec] = {
    "v1-Large": ModelSpec(
        name="v1-Large",
        stems=("vocals", "drums", "bass", "other"),
        encoder=EncoderConfig(dim=1280, depth=32),
        encoder_weights="stem-fission-v1-Large-encoder-8045edcd.pt",
        separator=SeparatorConfig(
            stems=1,
            dim=512,
            heads=8,
            bands=256,
            spectral_dim=192,
            spectral_heads=8,
            feature_layers=33,
            refinement_passes=3,
        ),
        separator_weights={
            ("vocals",): "stem-fission-v1-Large-vocals-9b7b98a7.pt",
            ("drums",): "stem-fission-v1-Large-drums-d6cba0a7.pt",
            ("bass",): "stem-fission-v1-Large-bass-ebeedc44.pt",
        },
        residual="other",
    ),
    "v1-Small": ModelSpec(
        name="v1-Small",
        stems=("vocals", "drums", "bass", "other"),
        encoder=EncoderConfig(dim=1024, depth=24),
        encoder_weights="stem-fission-v1-Small-encoder-da2aaa09.pt",
        separator=SeparatorConfig(
            stems=4,
            dim=384,
            heads=6,
            bands=128,
            spectral_dim=128,
            spectral_heads=4,
            feature_layers=25,
            strides=(1, 2, 4, 8, 8, 4, 2, 1),
            conv_kernel=9,
            value_gain=True,
        ),
        separator_weights={
            ("drums", "bass", "other", "vocals"): (
                "stem-fission-v1-Small-separator-967e9642.pt"
            ),
        },
        default_quality="medium",
    ),
    "dereverb-v1-Large": ModelSpec(
        name="dereverb-v1-Large",
        stems=("vocals", "reverb"),
        encoder=EncoderConfig(dim=1280, depth=32, loudest_channel=True),
        encoder_weights="stem-fission-dereverb-v1-Large-encoder-1b0c2502.pt",
        separator=SeparatorConfig(
            stems=1,
            dim=512,
            heads=8,
            bands=256,
            spectral_dim=192,
            spectral_heads=8,
            feature_layers=33,
            value_gain=True,
            band_bias=True,
        ),
        separator_weights={
            ("vocals",): "stem-fission-dereverb-v1-Large-separator-c089cc9b.pt",
        },
        residual="reverb",
        extend_edges=False,
    ),
}


@dataclass
class ModelConfig:
    """Serializable configuration compatible with ``mlx_audio.sts.utils.load_model``."""

    encoder: EncoderConfig
    separator: SeparatorConfig
    stems: tuple[str, ...] = ("vocals", "drums", "bass", "other")
    separator_groups: list[list[str]] = field(default_factory=list)
    residual: Optional[str] = None
    extend_edges: bool = True
    default_quality: str = "highest"
    model_name: str = "stem-fission"
    model_type: str = "stem_fission"
    sample_rate: int = SAMPLE_RATE

    def __post_init__(self) -> None:
        if isinstance(self.encoder, dict):
            self.encoder = EncoderConfig.from_dict(self.encoder)
        if isinstance(self.separator, dict):
            self.separator = SeparatorConfig.from_dict(self.separator)
        self.stems = tuple(self.stems)
        if not self.separator_groups:
            if self.residual is not None:
                self.separator_groups = [[s] for s in self.stems if s != self.residual]
            else:
                self.separator_groups = [list(self.stems)]
        else:
            self.separator_groups = [list(g) for g in self.separator_groups]

    @classmethod
    def from_preset(cls, name: str) -> "ModelConfig":
        if name not in MODELS:
            raise ValueError(
                f"Unknown Stem Fission model '{name}'. Choose from: {list(MODELS)}"
            )
        spec = MODELS[name]
        return cls(
            encoder=EncoderConfig(**asdict(spec.encoder)),
            separator=SeparatorConfig(**asdict(spec.separator)),
            stems=spec.stems,
            separator_groups=[list(g) for g in spec.separator_weights],
            residual=spec.residual,
            extend_edges=spec.extend_edges,
            default_quality=spec.default_quality,
            model_name=spec.name,
        )

    @classmethod
    def from_dict(cls, params: dict) -> "ModelConfig":
        valid = {
            "encoder",
            "separator",
            "stems",
            "separator_groups",
            "residual",
            "extend_edges",
            "default_quality",
            "model_name",
            "model_type",
            "sample_rate",
        }
        return cls(**{k: v for k, v in params.items() if k in valid})

    def to_dict(self) -> dict:
        data = asdict(self)
        data["stems"] = list(self.stems)
        data["separator"]["strides"] = list(self.separator.strides)
        return data


StemFissionConfig = ModelConfig
