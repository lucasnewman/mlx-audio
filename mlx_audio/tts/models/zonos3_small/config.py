"""Configuration and token table of ZONOS3-Small."""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field, fields

BOS = 2
EOS = 3
BPE_OFFSET = 4
TOKENS: dict[str, int] = {
    "system": 40964,
    "user": 40965,
    "assistant": 40966,
    "end": 40967,
    "audio": 40968,
    "tts": 40969,
    "asr": 40970,
    "generate": 40971,
    "caption": 40972,
    "chat": 40973,
    **{f"speaker:{k}": 40974 + k for k in range(1, 17)},
    "stream": 40991,
    "more": 40992,
    "eot": 40993,
    "ahead": 40994,
    "skip": 40995,
    **{f"backchannel:{k}": 40995 + k for k in range(1, 17)},
    **{f"pause:{k}": 41011 + k for k in range(1, 11)},
    "pauses": 41022,
}
ID_NAMES = {v: k for k, v in TOKENS.items()}
PAUSE_EDGES = (0.35, 0.5, 0.65, 0.85, 1.15, 1.5, 2.0, 2.8, 3.7, 5.0)

SAMPLE_RATE = 44100
FRAME_RATE = 15
N_CODEBOOKS = 10
CODEBOOK_SIZE = 4096
EOA = 4096
AUDIO_PAD = 4097
TEXT_PAD = 41088


def pause_bucket(seconds: float) -> int | None:
    """Pause bucket 1..10 of a silence, None under the smallest edge."""
    return bisect.bisect_right(PAUSE_EDGES, float(seconds) + 1e-9) or None


@dataclass(frozen=True)
class LMConfig:
    n_layers: int = 48
    dim: int = 2560
    head_dim: int = 128
    n_heads: int = 32
    n_kv_heads: int = 4
    ffn_dim_multiplier: float = 2.0
    multiple_of: int = 64
    moe_ffn_dim_multiplier: float = 1.0
    moe_multiple_of: int = 64
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    max_seqlen: int = 16384
    n_codebooks: int = 10
    codebook_size: int = 4096
    text_vocab: int = 41088
    block_attnres_block_size: int = 8
    moe_router_topk: int = 8
    moe_n_experts: int = 256
    moe_alpha: float = 0.25
    moe_start_from_layer: int = 1
    loss_softcap: float = 15.0
    gdn_inner_dim: int = 1536
    gdn_head_dim: int = 128
    gdn_v_heads: int = 24
    refcomp_x: int = 8
    refcomp_x_tts: int = 2
    refcomp_x_asr: int | None = 4
    refcomp_latent_dim: int = 1024
    refcomp_enc_dim: int = 1024
    refcomp_enc_layers: int = 16
    refcomp_enc_head_dim: int = 128
    refcomp_enc_ffn: int = 0

    @classmethod
    def from_dict(cls, model: dict) -> LMConfig:
        for key, wanted in (
            ("attention_pattern", "gdn3_global1"),
            ("residual_type", "block_attnres"),
            ("refcomp_encoder", "transformer"),
            ("gdn_split_ab", True),
            ("embedding_norm", True),
            ("speaker_enabled", False),
        ):
            if model.get(key, wanted) != wanted:
                raise ValueError(f"unsupported {key}: {model[key]!r}")
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in model.items() if k in names and v is not None})

    def is_gdn(self, layer: int) -> bool:
        return (layer + 1) % 4 != 0

    def is_moe(self, layer: int) -> bool:
        return layer >= self.moe_start_from_layer and self.moe_n_experts > 1

    def starts_block(self, layer: int) -> bool:
        return layer % (self.block_attnres_block_size // 2) == 0

    @staticmethod
    def _round(width: float, multiple: int) -> int:
        return int(multiple * ((width + multiple - 1) // multiple))

    @property
    def routed_dim(self) -> int:
        return max(1, int(round(self.dim * self.moe_alpha)))

    @property
    def expert_hidden(self) -> int:
        return self._round(self.dim * self.moe_ffn_dim_multiplier, self.moe_multiple_of)

    @property
    def ffn_hidden(self) -> int:
        return self._round(int(self.ffn_dim_multiplier * self.dim), self.multiple_of)

    @property
    def gdn_qk_heads(self) -> int:
        return self.gdn_inner_dim // self.gdn_head_dim

    @property
    def gdn_value_dim(self) -> int:
        return self.gdn_v_heads * self.gdn_head_dim

    @property
    def gdn_conv_dim(self) -> int:
        return 2 * self.gdn_inner_dim + self.gdn_value_dim

    @property
    def audio_vocab(self) -> int:
        return self.codebook_size + 2

    @property
    def refcomp_enc_hidden(self) -> int:
        return self.refcomp_enc_ffn or 64 * (
            (int(2.75 * self.refcomp_enc_dim) + 63) // 64
        )

    @property
    def x_user(self) -> int:
        """Latent frames per prompt row of user audio (transcription, translation, chat)."""
        return self.refcomp_x_asr or self.refcomp_x


@dataclass
class ModelConfig:
    model_type: str = "zonos3_small"
    lm: dict = field(default_factory=dict)
    # "nvfp4" (4-bit, native calibrated weights), "q8" or "bf16"
    experts: str = "nvfp4"
    wave_encoder: dict = field(default_factory=dict)
    model_path: str | None = None

    @classmethod
    def from_dict(cls, params):
        return cls(**{k: v for k, v in params.items() if k in cls.__dataclass_fields__})
