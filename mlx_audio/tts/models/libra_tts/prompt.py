"""Tokenizer and two-channel prompt construction for Libra-TTS."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np

from .config import ModelConfig


class Tokenizer:
    def __init__(self, cfg: ModelConfig):
        from tokenizers import Tokenizer as HFTokenizer

        self.tok = HFTokenizer.from_file(cfg.file("tokenizer.json"))

    def encode(self, text: str) -> List[int]:
        """Ids of ``<|im_start|>assistant\\n{text}<|im_end|>\\n<|im_start|>assistant\\n``."""
        return self.tok.encode(
            f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n",
            add_special_tokens=False,
        ).ids

    def encode_style(self, instruction: str) -> List[int]:
        """Ids of ``<|im_start|>user\\n{instruction}<|im_end|>\\n``."""
        return self.tok.encode(
            f"<|im_start|>user\n{instruction}<|im_end|>\n",
            add_special_tokens=False,
        ).ids

    def token_text(self, token_id: int) -> str:
        return self.tok.decode([token_id])

    def piece_ids(self, text: str) -> List[int]:
        return self.tok.encode(text, add_special_tokens=False).ids


@dataclass
class Prompt:
    text_ids: np.ndarray  # int32 [P]
    text_mask: np.ndarray  # bool [P]
    codec_ids: np.ndarray  # int32 [P]
    codec_mask: np.ndarray  # bool [P]

    def __len__(self) -> int:
        return int(self.text_ids.shape[0])


def build_prompt(
    cfg: ModelConfig,
    ids: Sequence[int],
    voice: str,
    lang: str,
    style_ids: Optional[Sequence[int]] = None,
) -> Prompt:
    """Build the two-channel prompt for one utterance.

    Layout (P positions):
      [style]                           text = style ids                codec = -
      <|im_start|> assistant \\n        text = role ids                 codec = -
      6 control positions               text = pad pad pad pad pad bos  codec = think think_bos lang think_eos voice pad
      N text tokens + tts_eos           text = x_1 .. x_N eos           codec = pad * (N + 1)
      1 position                        text = pad                      codec = bos
    """
    tokens, codec = cfg.tokens, cfg.codec_ids
    a = list(ids)
    if len(a) < 8 or a[0] != tokens["im_start"] or a[-5] != tokens["im_end"]:
        raise ValueError("unexpected prompt template tokens")
    role, text = list(style_ids or []) + a[:3], a[3:-5]
    codec_ctrl = [
        codec["think"],
        codec["think_bos"],
        cfg.language(lang)["id"],
        codec["think_eos"],
        cfg.voice_id(voice),
        codec["pad"],
    ]
    text_ctrl = [tokens["tts_pad"]] * (len(codec_ctrl) - 1) + [tokens["tts_bos"]]
    t_ids = role + text_ctrl + text + [tokens["tts_eos"], tokens["tts_pad"]]
    c_ids = (
        [0] * len(role) + codec_ctrl + [codec["pad"]] * (len(text) + 1) + [codec["bos"]]
    )
    c_mask = [False] * len(role) + [True] * (len(c_ids) - len(role))
    return Prompt(
        np.array(t_ids, np.int32),
        np.ones(len(t_ids), bool),
        np.array(c_ids, np.int32),
        np.array(c_mask, bool),
    )
