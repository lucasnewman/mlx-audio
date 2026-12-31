from __future__ import annotations

import re
import unicodedata
from typing import Optional

import mlx.core as mx
import numpy as np

# ---------------------------------------------------------------------------
# Japanese text normalisation
# Ported from Irodori-TTS/irodori_tts/text_normalization.py (pure Python).
# ---------------------------------------------------------------------------

_SIMPLE_REPLACE_MAP: dict[str, str] = {
    "\t": "",
    "[n]": "",
    r"\[n\]": "",
    "\u3000": "",  # ideographic space
    "？": "?",
    "！": "!",
    "♥": "♡",
    "●": "○",
    "◯": "○",
    "〇": "○",
}

_REGEX_REPLACE_MAP: dict[re.Pattern[str], str] = {
    re.compile(r"[;▼♀♂《》≪≫①②③④⑤⑥]"): "",
    re.compile(
        r"[\u02d7\u2010-\u2015\u2043\u2212\u23af\u23e4\u2500\u2501\u2e3a\u2e3b]"
    ): "",
    re.compile(r"[\uff5e\u301C]"): "ー",
    re.compile(r"…{3,}"): "……",
}

_BRACKET_PAIRS = {"「": "」", "『": "』", "（": "）", "【": "】", "(": ")"}


def strip_outer_brackets(text: str) -> str:
    """
    Remove bracket pairs that enclose the whole string, repeatedly.

    Depth tracking matters: in 「前半」と「後半」 the leading 「 closes before the
    end, so nothing is stripped.
    """
    while True:
        if len(text) < 2:
            break

        start_char = text[0]
        end_char = text[-1]

        if start_char in _BRACKET_PAIRS and _BRACKET_PAIRS[start_char] == end_char:
            depth = 0
            is_enclosing_all = True

            for i, char in enumerate(text):
                if char == start_char:
                    depth += 1
                elif char == end_char:
                    depth -= 1

                if depth == 0 and i < len(text) - 1:
                    is_enclosing_all = False
                    break

            if is_enclosing_all and depth == 0:
                text = text[1:-1]
                continue

        break

    return text


def normalize_text(text: str) -> str:
    """
    Normalise Japanese text for TTS input.

    Mirrors Irodori-TTS/irodori_tts/text_normalization.py step for step,
    including the NFKC pass that folds fullwidth alphanumerics, halfwidth
    kana and characters such as ㈱ or Ⅲ.
    """
    for old, new in _SIMPLE_REPLACE_MAP.items():
        text = text.replace(old, new)

    for pattern, replacement in _REGEX_REPLACE_MAP.items():
        text = pattern.sub(replacement, text)

    text = strip_outer_brackets(text)

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("...", "…")
    text = text.replace("..", "…")

    return text


# ---------------------------------------------------------------------------
# Tokenisation
# ---------------------------------------------------------------------------


def encode_text(
    text: str,
    tokenizer,
    max_length: int,
    add_bos: bool = True,
) -> tuple[mx.array, mx.array]:
    """
    Tokenise a single text string using a HuggingFace tokenizer.

    Matches Irodori's PretrainedTextTokenizer behaviour:
      - special tokens are NOT added by the HF tokenizer
      - BOS is prepended manually when add_bos=True
      - right-padding to max_length with pad_token_id

    Returns
    -------
    input_ids : mx.array  shape (1, max_length)  int32
    mask      : mx.array  shape (1, max_length)  bool
    """
    # Ensure right-padding (tokenizer default may differ)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            raise ValueError(
                "Tokenizer has no pad_token_id. Set a pad token before inference."
            )

    token_ids: list[int] = tokenizer.encode(text, add_special_tokens=False)

    if add_bos:
        if tokenizer.bos_token_id is None:
            raise ValueError("Tokenizer has no bos_token_id but add_bos=True.")
        token_ids.insert(0, int(tokenizer.bos_token_id))

    # Truncate
    token_ids = token_ids[:max_length]
    n = len(token_ids)

    # Pad
    pad_id = int(tokenizer.pad_token_id)
    padded = token_ids + [pad_id] * (max_length - n)

    ids_np = np.array([padded], dtype=np.int32)
    mask_np = np.zeros((1, max_length), dtype=bool)
    mask_np[0, :n] = True

    return mx.array(ids_np), mx.array(mask_np)


# ---------------------------------------------------------------------------
# v5 text normalisation and annotation tags
# Ported from Irodori-TTS/irodori_tts/text_normalization.py (v5).
# ---------------------------------------------------------------------------

# v5 changed several replacements: a tab and an ideographic space become a
# space instead of being dropped, ";" is kept, and the dash-like characters are
# mapped to "-" / "—" instead of being removed, so English keeps its word
# boundaries. Kept separate from normalize_text() so v1-v4.1 stay byte-exact.
_V5_SIMPLE_REPLACE_MAP: dict[str, str] = {
    "\t": " ",
    r"\[n\]": "",
    "[n]": "",
    "　": " ",  # ideographic space
    "？": "?",
    "！": "!",
    "♥": "♡",
    "●": "○",
    "◯": "○",
    "〇": "○",
}

_V5_REGEX_REPLACE_MAP: dict[re.Pattern[str], str] = {
    # U+E63E is a private-use character that upstream's class also drops; it is
    # written out here because it is invisible in the literal.
    re.compile("[▼♀♂《》≪≫①②③④⑤⑥]"): "",
    re.compile(r"[˗‐-‒⁃−]"): "-",
    re.compile(r"[―⸺⸻]"): "—",
    re.compile(r"[⎯⏤─━]"): "",
    re.compile(r"[～〜]"): "ー",
    re.compile(r"…{3,}"): "……",
}

# A complete [description] or <tag>, as written in the text.
ANNOTATION_TAG_PATTERN = re.compile(r"\[[^\[\]]*\]|<[^<>]*>")


def strip_annotation_tags(text: str) -> str:
    """Remove annotation syntax and descriptions, keeping the spoken text."""
    return ANNOTATION_TAG_PATTERN.sub("", text)


def tag_dropout_text(text: str) -> Optional[str]:
    """The tag-free variant of ``text``, or None when it has no tags to drop
    (or dropping them would leave nothing to speak)."""
    stripped = strip_annotation_tags(text)
    return stripped if stripped != text and stripped.strip() else None


def normalize_text_v5(text: str, *, preserve_tags: bool = False) -> str:
    """Normalise reading text for v5, optionally keeping complete tags verbatim.

    Tags are protected before whole-text normalisation so that bracket
    stripping keeps its original scope instead of stripping brackets around
    each text fragment. Tag names and descriptions are not interpreted here.
    """
    tags: list[str] = []
    marker = ""
    if preserve_tags:
        marker = ""
        while marker in text:
            marker = chr(ord(marker) + 1)

        def protect(match: re.Match) -> str:
            tags.append(match.group())
            return f"{marker}{len(tags) - 1}{marker}"

        text = ANNOTATION_TAG_PATTERN.sub(protect, text)

    for old, new in _V5_SIMPLE_REPLACE_MAP.items():
        text = text.replace(old, new)

    for pattern, replacement in _V5_REGEX_REPLACE_MAP.items():
        text = pattern.sub(replacement, text)

    text = strip_outer_brackets(text)

    text = unicodedata.normalize("NFKC", text)

    text = text.replace("...", "…")
    text = text.replace("..", "…")

    for index, tag in enumerate(tags):
        text = text.replace(f"{marker}{index}{marker}", tag)

    return text


def encode_text_exact(
    text: str,
    tokenizer,
    limit: int,
    add_bos: bool = True,
    name: str = "text",
) -> tuple[mx.array, mx.array]:
    """Tokenise one string to its exact length: ids (1, n) and mask (1, n).

    Mirrors Irodori's ``encode_strict``: nothing is truncated, and an empty
    result or one longer than ``limit`` tokens is an error. The mask is all
    True; a caller that wants the condition dropped clears it.
    """
    if limit <= 0:
        raise ValueError(f"{name} token limit must be positive, got {limit}")
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    token_ids: list[int] = tokenizer.encode(text, add_special_tokens=False)
    if add_bos:
        if tokenizer.bos_token_id is None:
            raise ValueError("Tokenizer has no bos_token_id but add_bos=True.")
        token_ids.insert(0, int(tokenizer.bos_token_id))
    if not token_ids or len(token_ids) > limit:
        raise ValueError(
            f"{name}: {len(token_ids)} tokens outside [1,{limit}]; "
            "truncation is disabled"
        )

    ids = mx.array(np.array([token_ids], dtype=np.int32))
    return ids, mx.ones((1, len(token_ids)), dtype=mx.bool_)
