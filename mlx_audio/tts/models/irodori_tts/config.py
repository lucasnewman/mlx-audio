from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from mlx_audio.tts.models.base import BaseModelArgs


@dataclass
class IrodoriDiTConfig(BaseModelArgs):
    # Flow parameterization: "rf_velocity" (standard RF, 40-step default) or
    # "meanflow" (MeanFlow distillation target, 4-step default). MeanFlow
    # checkpoints add a delta_cond_module that conditions on the sampling
    # interval length (t - r) in addition to t itself.
    flow_parameterization: str = "rf_velocity"

    # Audio latent dimensions (v2: 32-dim Semantic-DACVAE, v1: 128-dim DACVAE)
    latent_dim: int = 32
    latent_patch_size: int = 1

    # DiT backbone
    model_dim: int = 1280
    num_layers: int = 12
    num_heads: int = 20
    mlp_ratio: float = 2.875
    text_mlp_ratio: Optional[float] = 2.6
    speaker_mlp_ratio: Optional[float] = 2.6

    # Text encoder
    text_vocab_size: int = 99574
    text_tokenizer_repo: str = "llm-jp/llm-jp-3-150m"
    text_add_bos: bool = True
    text_dim: int = 512
    text_layers: int = 10
    text_heads: int = 8

    # Pretrained text encoder (v4): a shared ModernBERT backbone feeds separate
    # text/caption projectors instead of the two scratch-trained encoders.
    text_encoder_type: str = "scratch"
    text_encoder_revision: Optional[str] = None
    text_encoder_config: Optional[dict] = None
    pretrained_projector_type: str = "linear"
    pretrained_projector_hidden_ratio: float = 2.0
    pretrained_projector_dropout: float = 0.0

    # Speaker (reference latent) encoder
    speaker_dim: int = 768
    speaker_layers: int = 8
    speaker_heads: int = 12
    speaker_patch_size: int = 1

    # Conditioning
    timestep_embed_dim: int = 512
    adaln_rank: int = 192
    norm_eps: float = 1e-5

    # Caption (Voice Design) conditioning — can coexist with speaker (v3 VoiceDesign dual mode)
    use_caption_condition: bool = False
    use_speaker_condition: Optional[bool] = None
    caption_vocab_size: Optional[int] = None
    caption_tokenizer_repo: Optional[str] = None
    caption_add_bos: Optional[bool] = None
    caption_dim: Optional[int] = None
    caption_layers: Optional[int] = None
    caption_heads: Optional[int] = None
    caption_mlp_ratio: Optional[float] = None

    # Duration predictor (v3)
    use_duration_predictor: bool = False
    duration_aux_dim: int = 14
    duration_hidden_dim: int = 1024
    duration_layers: int = 3
    duration_dropout: float = 0.1
    duration_attention_heads: int = 8
    duration_architecture: str = "token_sum_adarn_zero_no_aux"
    duration_token_init_frames: float = 9.0
    duration_speaker_fusion: str = "adarn_zero"
    duration_caption_fusion: str = "adarn_zero"
    duration_caption_pooling: str = "masked_mean"

    @property
    def use_pretrained_text_encoder(self) -> bool:
        return str(self.text_encoder_type).strip().lower() == "pretrained"

    @property
    def use_meanflow(self) -> bool:
        return str(self.flow_parameterization).strip().lower() == "meanflow"

    @property
    def use_speaker_condition_resolved(self) -> bool:
        if self.use_speaker_condition is None:
            return not self.use_caption_condition
        return bool(self.use_speaker_condition)

    @property
    def caption_vocab_size_resolved(self) -> int:
        return (
            self.caption_vocab_size
            if self.caption_vocab_size is not None
            else self.text_vocab_size
        )

    @property
    def caption_tokenizer_repo_resolved(self) -> str:
        return (
            self.caption_tokenizer_repo
            if self.caption_tokenizer_repo is not None
            else self.text_tokenizer_repo
        )

    @property
    def caption_add_bos_resolved(self) -> bool:
        return (
            self.caption_add_bos
            if self.caption_add_bos is not None
            else self.text_add_bos
        )

    @property
    def caption_dim_resolved(self) -> int:
        return self.caption_dim if self.caption_dim is not None else self.text_dim

    @property
    def caption_layers_resolved(self) -> int:
        return (
            self.caption_layers if self.caption_layers is not None else self.text_layers
        )

    @property
    def caption_heads_resolved(self) -> int:
        return self.caption_heads if self.caption_heads is not None else self.text_heads

    @property
    def caption_mlp_ratio_resolved(self) -> float:
        if self.caption_mlp_ratio is not None:
            return float(self.caption_mlp_ratio)
        return self.text_mlp_ratio_resolved

    @property
    def patched_latent_dim(self) -> int:
        return self.latent_dim * self.latent_patch_size

    @property
    def speaker_patched_latent_dim(self) -> int:
        return self.patched_latent_dim * self.speaker_patch_size

    @property
    def text_mlp_ratio_resolved(self) -> float:
        return (
            self.mlp_ratio
            if self.text_mlp_ratio is None
            else float(self.text_mlp_ratio)
        )

    @property
    def speaker_mlp_ratio_resolved(self) -> float:
        return (
            self.mlp_ratio
            if self.speaker_mlp_ratio is None
            else float(self.speaker_mlp_ratio)
        )


@dataclass
class SamplerConfig(BaseModelArgs):
    num_steps: int = 40
    cfg_scale_text: float = 3.0
    cfg_scale_speaker: float = 5.0
    cfg_scale_caption: float = 3.0
    cfg_guidance_mode: str = "independent"
    cfg_min_t: float = 0.5
    cfg_max_t: float = 1.0
    truncation_factor: Optional[float] = None
    rescale_k: Optional[float] = None
    rescale_sigma: Optional[float] = None
    context_kv_cache: bool = True
    speaker_kv_scale: Optional[float] = None
    speaker_kv_min_t: Optional[float] = 0.9
    speaker_kv_max_layers: Optional[int] = None
    sequence_length: int = 750
    # Sway Sampling (v3)
    t_schedule_mode: str = "linear"
    sway_coeff: float = -1.0
    # Duration prediction (v3)
    duration_scale: float = 1.0
    min_seconds: float = 0.5
    max_seconds: float = 30.0


# Scoped style tags of the v5 text vocabulary, appended after the backbone
# vocabulary in this order (ids 102400..102413 with the default 102400-token
# ModernBERT-ja vocabulary).
V5_TEXT_SPECIAL_TOKENS: tuple[str, ...] = (
    "<whisper>",
    "</whisper>",
    "<emphasis>",
    "</emphasis>",
    "<soft>",
    "</soft>",
    "<fast>",
    "</fast>",
    "<slow>",
    "</slow>",
    "<stress>",
    "</stress>",
    "<forceful>",
    "</forceful>",
)


@dataclass
class IrodoriV5DiTConfig(BaseModelArgs):
    """v5 architecture: five conditions (text, speaker, voice, style, prefix).

    Unlike v1-v4.1 (:class:`IrodoriDiTConfig`) the captions have their own
    pretrained backbone, the Voice and Style captions are separate conditions
    with their own projectors and guidance, a prefix encoder reads the audio a
    continuation follows, and the duration predictor is tag-aware.
    """

    flow_parameterization: str = "rf_velocity"

    # Audio latents (Semantic-DACVAE-Japanese-32dim, 25 frames/s)
    latent_dim: int = 32

    # DiT backbone
    model_dim: int = 1280
    num_layers: int = 12
    num_heads: int = 20
    mlp_ratio: float = 2.875

    # Text / caption backbones. The caption backbone has the same architecture
    # as the text one but independent weights, so one config describes both.
    text_vocab_size: int = 102400
    text_special_tokens: list = field(
        default_factory=lambda: list(V5_TEXT_SPECIAL_TOKENS)
    )
    text_tokenizer_repo: str = "sbintuitions/modernbert-ja-310m"
    text_encoder_revision: Optional[str] = None
    text_encoder_config: Optional[dict] = None
    text_add_bos: bool = True
    pretrained_projector_hidden_ratio: float = 2.0
    pretrained_projector_dropout: float = 0.0
    text_dim: int = 512
    caption_dim: int = 512

    # Speaker reference encoder
    speaker_dim: int = 768
    speaker_layers: int = 8
    speaker_heads: int = 12
    speaker_mlp_ratio: float = 2.6
    speaker_patch_size: int = 4

    # Prefix (preceding audio) encoder: same structure, own weights
    prefix_dim: int = 768
    prefix_layers: int = 8
    prefix_heads: int = 12
    prefix_mlp_ratio: float = 2.6
    prefix_patch_size: int = 4

    # Conditioning
    timestep_embed_dim: int = 512
    adaln_rank: int = 192
    norm_eps: float = 1e-5

    # Duration predictor (tag-aware token sum)
    use_duration_predictor: bool = True
    duration_hidden_dim: int = 1024
    duration_layers: int = 3
    duration_token_init_frames: float = 8.2
    duration_bracket_init_frames: float = 13.0

    @property
    def use_meanflow(self) -> bool:
        return str(self.flow_parameterization).strip().lower() == "meanflow"

    @property
    def text_special_tokens_resolved(self) -> tuple[str, ...]:
        return tuple(self.text_special_tokens or ())

    @property
    def text_vocab_size_resolved(self) -> int:
        """Backbone vocabulary including the appended scoped-tag tokens."""
        return int(self.text_vocab_size) + len(self.text_special_tokens_resolved)

    @property
    def scope_token_pairs(self) -> list:
        """``(opening id, closing id)`` of every ``<name>``/``</name>`` pair."""
        tokens = self.text_special_tokens_resolved
        ids = {token: int(self.text_vocab_size) + i for i, token in enumerate(tokens)}
        pairs = []
        for token, token_id in ids.items():
            if token.startswith("<") and not token.startswith("</"):
                close = "</" + token[1:]
                if close in ids:
                    pairs.append((token_id, ids[close]))
        return pairs

    @property
    def speaker_patched_latent_dim(self) -> int:
        return self.latent_dim * self.speaker_patch_size

    @property
    def prefix_patched_latent_dim(self) -> int:
        return self.latent_dim * self.prefix_patch_size


@dataclass
class SamplerV5Config(BaseModelArgs):
    """Default sampling settings of a v5 checkpoint (see upstream docs/parameters.md)."""

    num_steps: int = 40
    cfg_guidance_mode: str = "independent"
    cfg_scale_text: float = 3.0
    cfg_scale_speaker: float = 5.0
    cfg_scale_voice: float = 3.0
    cfg_scale_style: float = 5.0
    cfg_scale_tag: float = 5.0
    cfg_min_t: float = 0.5
    cfg_max_t: float = 1.0
    cfg_min_t_voice: float = 0.7
    cfg_min_t_style: float = 0.7
    cfg_min_t_tag: float = 0.7
    truncation_factor: Optional[float] = None
    rescale_k: Optional[float] = None
    rescale_sigma: Optional[float] = None
    # There is no context_kv_cache switch here: the v5 sampler runs its
    # guidance branches one after another over one set of projected condition
    # keys and values, so the cache is what makes the branches free and
    # turning it off would only recompute identical projections.
    speaker_kv_scale: Optional[float] = None
    # None resolves to 0.9 once speaker_kv_scale is set, as upstream's infer.py does.
    speaker_kv_min_t: Optional[float] = None
    speaker_kv_max_layers: Optional[int] = None
    speaker_uncond_mode: str = "mask"
    t_schedule_mode: str = "linear"
    sway_coeff: float = -1.0

    # Length of the generated audio
    duration_scale: float = 1.0
    min_seconds: float = 0.5
    # None uses the checkpoint's clip length (max_clip_frames).
    max_seconds: Optional[float] = None

    # Reference audio preprocessing
    ref_normalize_db: Optional[float] = -16.0
    ref_ensure_max: bool = True

    # Tail trimming of the decoded candidate
    trim_tail: bool = True
    tail_window_size: int = 20
    tail_std_threshold: float = 0.05
    tail_mean_threshold: float = 0.1


@dataclass
class ModelConfig(BaseModelArgs):
    model_type: str = "irodori_tts"
    # 4 selects the shared v1-v4.1 architecture, 5 the v5 one.
    model_version: int = 4
    sample_rate: int = 48000

    max_text_length: int = 256
    max_caption_length: int = 512
    # v5 splits the single caption into a Voice and a Style caption.
    max_voice_length: int = 256
    max_style_length: int = 256
    # v5 clip geometry, in latent frames (25 per second): the longest target of
    # one pass, the longest preceding audio of a continuation, and the target
    # length kept free when the two compete for the clip.
    max_clip_frames: int = 1500
    max_prefix_frames: int = 1500
    min_frames: int = 25
    max_speaker_latent_length: int = 6400
    # Recommended cap on total reference audio duration. v4 and v5 were trained
    # with up to 120s of (optionally multi-clip) reference; earlier versions 30s.
    ref_max_seconds: float = 30.0
    # DACVAE hop_length = 2*8*10*12 = 1920 (48kHz)
    audio_downsample_factor: int = 1920

    dacvae_repo: str = "Aratako/Semantic-DACVAE-Japanese-32dim"
    model_path: Optional[str] = None

    dit: IrodoriDiTConfig | IrodoriV5DiTConfig = field(default_factory=IrodoriDiTConfig)
    sampler: SamplerConfig | SamplerV5Config = field(default_factory=SamplerConfig)

    @property
    def is_v5(self) -> bool:
        return int(self.model_version) >= 5

    @classmethod
    def from_dict(cls, config: dict) -> "ModelConfig":
        dit_raw = config.get("dit", {}) or {}
        # A v5 config is marked by model_version; older conversions of v5 are
        # recognized by the prefix encoder, which only v5 has.
        version = int(config.get("model_version", 5 if "prefix_dim" in dit_raw else 4))
        is_v5 = version >= 5
        dit_cls = IrodoriV5DiTConfig if is_v5 else IrodoriDiTConfig
        sampler_cls = SamplerV5Config if is_v5 else SamplerConfig
        return cls(
            model_type=config.get("model_type", "irodori_tts"),
            model_version=version,
            sample_rate=config.get("sample_rate", 48000),
            max_text_length=config.get("max_text_length", 1024 if is_v5 else 256),
            max_caption_length=config.get("max_caption_length", 512),
            max_voice_length=config.get("max_voice_length", 256),
            max_style_length=config.get("max_style_length", 256),
            max_clip_frames=config.get("max_clip_frames", 1500),
            max_prefix_frames=config.get("max_prefix_frames", 1500),
            min_frames=config.get("min_frames", 25),
            max_speaker_latent_length=config.get("max_speaker_latent_length", 6400),
            ref_max_seconds=config.get("ref_max_seconds", 30.0),
            audio_downsample_factor=config.get("audio_downsample_factor", 1920),
            dacvae_repo=config.get(
                "dacvae_repo", "Aratako/Semantic-DACVAE-Japanese-32dim"
            ),
            model_path=config.get("model_path"),
            dit=dit_cls.from_dict(dit_raw),
            sampler=sampler_cls.from_dict(config.get("sampler", {}) or {}),
        )
