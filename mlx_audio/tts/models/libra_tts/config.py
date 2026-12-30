from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from mlx_audio.tts.models.base import BaseModelArgs


def _default_tokens() -> Dict[str, int]:
    return {
        "im_start": 151644,
        "im_end": 151645,
        "assistant": 77091,
        "newline": 198,
        "user": 872,
        "tts_pad": 151671,
        "tts_bos": 151672,
        "tts_eos": 151673,
    }


def _default_codec_ids() -> Dict[str, int]:
    return {
        "pad": 2148,
        "bos": 2149,
        "eos": 2150,
        "think": 2154,
        "nothink": 2155,
        "think_bos": 2156,
        "think_eos": 2157,
    }


def _default_languages() -> Dict[str, Dict[str, Any]]:
    return {
        "en": {"name": "english", "id": 2050, "chars_per_second": 13.8},
        "de": {"name": "german", "id": 2053, "chars_per_second": 14.5},
        "fr": {"name": "french", "id": 2061, "chars_per_second": 15.3},
        "es": {"name": "spanish", "id": 2054, "chars_per_second": 13.2},
        "it": {"name": "italian", "id": 2070, "chars_per_second": 14.2},
        "pt": {"name": "portuguese", "id": 2071, "chars_per_second": 13.5},
        "ru": {"name": "russian", "id": 2069, "chars_per_second": 13.0},
        "ja": {"name": "japanese", "id": 2058, "chars_per_second": 5.1},
        "ko": {"name": "korean", "id": 2064, "chars_per_second": 5.9},
        "zh": {"name": "chinese", "id": 2055, "chars_per_second": 4.3},
        "hi": {"name": "hindi", "id": 2051, "chars_per_second": 11.7},
        "pa": {"name": "punjabi", "id": 2052, "chars_per_second": 12.3},
        "ar": {"name": "arabic", "id": 2056, "chars_per_second": 9.8},
        "id": {"name": "indonesian", "id": 2057, "chars_per_second": 15.3},
        "bn": {"name": "bengali", "id": 2059, "chars_per_second": 12.8},
        "ur": {"name": "urdu", "id": 2060, "chars_per_second": 12.4},
    }


def _default_voices() -> List[Dict[str, Any]]:
    return [
        {"name": "nina", "display": "Nina", "gender": "female", "id": 3062},
        {"name": "sofia", "display": "Sofia", "gender": "female", "id": 3063},
        {"name": "aliya", "display": "Aliya", "gender": "female", "id": 3064},
        {"name": "omar", "display": "Omar", "gender": "male", "id": 3067},
        {"name": "jon", "display": "Jon", "gender": "male", "id": 3068},
        {"name": "bob", "display": "Bob", "gender": "male", "id": 3069},
        {"name": "maya", "display": "Maya", "gender": "female", "id": 3070},
        {"name": "sam", "display": "Sam", "gender": "male", "id": 3071},
    ]


@dataclass
class StackConfig(BaseModelArgs):
    layers: int = 14
    heads: int = 16
    kv_heads: int = 8
    head_dim: int = 128
    intermediate: int = 6144
    eps: float = 1e-6
    rope_theta: float = 1000000.0
    hidden: int = 2048
    vocab: int = 3072
    rank: Optional[int] = 384


def _default_predictor_config() -> StackConfig:
    return StackConfig(
        layers=5,
        heads=16,
        kv_heads=8,
        head_dim=128,
        intermediate=3072,
        eps=1e-6,
        rope_theta=1000000.0,
        hidden=1024,
        vocab=2048,
        rank=192,
    )


@dataclass
class CodecConfig(BaseModelArgs):
    num_quantizers: int = 16
    codebook_size: int = 2048
    codebook_dim: int = 256
    hidden_size: int = 512
    latent_dim: int = 1024
    decoder_dim: int = 1536
    num_hidden_layers: int = 8
    num_attention_heads: int = 16
    head_dim: int = 64
    intermediate_size: int = 1024
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    sliding_window: int = 72
    upsample_rates: List[int] = field(default_factory=lambda: [8, 5, 4, 3])
    upsampling_ratios: List[int] = field(default_factory=lambda: [2, 2])
    decode_upsample_rate: int = 1920


@dataclass
class SamplingConfig(BaseModelArgs):
    temperature: float = 0.5
    top_k: int = 50
    repetition_penalty: float = 1.05
    min_new_frames: int = 2
    sub_temperature: float = 0.5
    sub_top_k: int = 50


@dataclass
class ModelConfig(BaseModelArgs):
    model_type: str = "libra-tts"
    name: str = "Libra-TTS"
    sample_rate: int = 24000
    frame_rate: float = 12.5
    max_frames: int = 1200
    talker: StackConfig = field(default_factory=StackConfig)
    predictor: StackConfig = field(default_factory=_default_predictor_config)
    num_code_groups: int = 16
    codebook_size: int = 2048
    text_vocab_size: int = 151936
    text_emb_rank: Optional[int] = 256
    codec_emb_rank: Optional[int] = None
    pred_emb_rank: Optional[int] = 128
    pred_head_rank: Optional[int] = 128
    has_pred_proj: Optional[bool] = None
    tokens: Dict[str, int] = field(default_factory=_default_tokens)
    codec_ids: Dict[str, int] = field(default_factory=_default_codec_ids)
    suppressed_code0: List[int] = field(default_factory=lambda: [2048, 3072])
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    languages: Dict[str, Dict[str, Any]] = field(default_factory=_default_languages)
    voices: List[Dict[str, Any]] = field(default_factory=_default_voices)
    default_voice: str = "nina"
    styles: Dict[str, List[str]] = field(default_factory=dict)
    paces: Dict[str, str] = field(
        default_factory=lambda: {"slow": "slowly", "fast": "quickly"}
    )
    tags: List[str] = field(default_factory=list)
    codec: CodecConfig = field(default_factory=CodecConfig)
    precision: Dict[str, str] = field(
        default_factory=lambda: {
            "model": "bfloat16",
            "codec_head": "float32",
            "codec_body": "float16",
        }
    )
    model_path: Optional[str] = None

    @classmethod
    def from_dict(cls, params: Dict[str, Any]) -> "ModelConfig":
        data = dict(params)
        if isinstance(data.get("talker"), dict):
            talker_dict = dict(data["talker"])
            talker_dict.setdefault("rank", 384)
            data["talker"] = StackConfig.from_dict(talker_dict)
        if isinstance(data.get("predictor"), dict):
            pred_dict = dict(data["predictor"])
            pred_dict.setdefault("rank", 192)
            data["predictor"] = StackConfig.from_dict(pred_dict)
        if isinstance(data.get("codec"), dict):
            data["codec"] = CodecConfig.from_dict(data["codec"])
        if isinstance(data.get("sampling"), dict):
            data["sampling"] = SamplingConfig.from_dict(data["sampling"])
        return super().from_dict(data)

    @property
    def num_groups(self) -> int:
        return self.num_code_groups

    @property
    def suppressed(self) -> Tuple[int, int]:
        return (int(self.suppressed_code0[0]), int(self.suppressed_code0[1]))

    @property
    def voice_map(self) -> Dict[str, Dict[str, Any]]:
        return {v["name"].lower(): v for v in self.voices}

    @property
    def use_pred_proj(self) -> bool:
        if self.has_pred_proj is not None:
            return self.has_pred_proj
        return self.talker.hidden != self.predictor.hidden

    def file(self, *parts: str) -> str:
        return os.path.join(self.model_path or "", *parts)

    def normalize_language(self, lang: str) -> str:
        key = lang.strip().lower()
        if key in self.languages:
            return key
        for code, info in self.languages.items():
            if info.get("name", "").lower() == key:
                return code
        raise ValueError(
            f"unknown language {lang!r}; one of {', '.join(sorted(self.languages))}"
        )

    def language(self, lang: str) -> Dict[str, Any]:
        return self.languages[self.normalize_language(lang)]

    def style_text(
        self, style: Optional[str], pace: Optional[str] = None
    ) -> Optional[str]:
        """Resolve a style name or phrasing with an optional pace into the prompt instruction."""
        if style is None:
            if pace is not None:
                raise ValueError("pace needs a style, e.g. style='calm', pace='slow'")
            return None
        s = style.strip().lower()
        if pace is None and "," in s and s not in self.styles:
            if not any(s in ph for ph in self.styles.values()):
                head, tail = s.rsplit(",", 1)
                tail = tail.strip()
                pace_by_word = {v.lower(): k for k, v in self.paces.items()}
                if tail in self.paces:
                    s, pace = head.strip(), tail
                elif tail in pace_by_word:
                    s, pace = head.strip(), pace_by_word[tail]
        if s in self.styles:
            s = self.styles[s][0]
        elif not any(s in ph for ph in self.styles.values()):
            raise ValueError(
                f"unknown style {style!r}; one of {', '.join(self.styles)}"
            )
        if pace is not None:
            pace_key = pace.strip().lower()
            if pace_key not in self.paces:
                raise ValueError(
                    f"unknown pace {pace!r}; one of {', '.join(self.paces)}"
                )
            s += ", " + self.paces[pace_key]
        return s

    def voice_id(self, voice: str) -> int:
        v = voice.strip().lower()
        voices = self.voice_map
        if v not in voices:
            raise ValueError(f"unknown voice {voice!r}; one of {', '.join(voices)}")
        return int(voices[v]["id"])


Config = ModelConfig
