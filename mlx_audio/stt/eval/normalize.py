"""Text normalization for STT WER evaluation."""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE_RE = re.compile(r"\s+")
_APOSTROPHES = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201b": "'",
    "\u2032": "'",
}


def normalize_for_wer(text: str) -> str:
    """Normalize text for Seed-TTS-style WER scoring.

    Remove punctuation while preserving apostrophes in contractions, lowercase
    the text, normalize it to NFC, and collapse whitespace.
    """
    if not text:
        return ""

    for src, dst in _APOSTROPHES.items():
        text = text.replace(src, dst)

    chars: list[str] = []
    for char in text:
        if char == "'":
            chars.append(char)
            continue
        if unicodedata.category(char).startswith("P"):
            continue
        chars.append(char)

    # Lowercasing can create new sequences that compose in NFC.
    normalized = unicodedata.normalize("NFC", "".join(chars).lower())
    return _WHITESPACE_RE.sub(" ", normalized).strip()
