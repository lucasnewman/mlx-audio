"""Inference configuration for the SaruLab MT-Sidon release."""

from dataclasses import dataclass, field, fields
from math import prod

from mlx_audio.base import BaseModelArgs
from mlx_audio.sts.models.dialogue_sidon.config import EncoderConfig


def _encoder(config):
    return EncoderConfig(**{f.name: config[f.name] for f in fields(EncoderConfig)})


@dataclass
class ModelConfig(BaseModelArgs):
    model_type: str = "mt_sidon"
    sample_rate: int = 24000
    encoder: EncoderConfig = field(
        default_factory=lambda: EncoderConfig(num_hidden_layers=24)
    )
    vae_encoder: EncoderConfig = field(
        default_factory=lambda: EncoderConfig(num_hidden_layers=8)
    )
    bottleneck_dim: int = 512
    latent_dim: int = 32
    readout_dim: int = 1280
    decoder_channels: int = 1536
    decoder_rates: list[int] = field(default_factory=lambda: [8, 5, 4, 3])
    max_speakers: int = 4
    diarizer: str = "mlx-community/Nemotron-3-Diarization"

    def __post_init__(self):
        for name in ("encoder", "vae_encoder"):
            value = getattr(self, name)
            if isinstance(value, dict):
                setattr(self, name, EncoderConfig(**value))
        if self.sample_rate != 24000 or prod(self.decoder_rates) != 480:
            raise ValueError("MT-Sidon requires a 24 kHz decoder with a 480-sample hop")
        if not 1 <= self.max_speakers <= 8:
            raise ValueError("max_speakers must be between 1 and 8")

    @classmethod
    def from_dict(cls, config):
        if config.get("format") == "mtsidon":
            if config.get("version") != 1:
                raise ValueError(
                    f"Unsupported MT-Sidon release version {config.get('version')}"
                )
            cfg = config["cfg"]
            vae = cfg["vae"]
            return cls(
                encoder=_encoder(cfg["conditioner"]["hf_config"]),
                vae_encoder=_encoder(vae["hf_config"]),
                bottleneck_dim=vae["hidden_dim"],
                latent_dim=vae["latent_dim"],
                readout_dim=cfg["readout"]["hidden"],
                decoder_channels=vae["decoder_channels"],
                decoder_rates=vae["decoder_rates"],
                max_speakers=cfg["kernels"]["max_speakers"],
            )
        return super().from_dict(config)
