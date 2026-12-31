# Adapted from Zyphra's ZONOS3-Small inference engine (Apache-2.0):
# https://github.com/Zyphra/ZONOS3-Small
"""Text ids: SuperBPE plus single ids for speaker labels and pause tags."""

from __future__ import annotations

import re
from pathlib import Path

from .config import (
    BPE_OFFSET,
    EOS,
    ID_NAMES,
    PAUSE_EDGES,
    TEXT_PAD,
    TOKENS,
    pause_bucket,
)

SPECIAL_SURFACE = re.compile(
    r"\[(?P<bc>backchannel:)?speaker[: ](?P<k>\d{1,2})\]"
    r"|\[pause:(?P<p>\d+(?:\.\d+)?)s?\]"
)


class SmallTokenizer:
    def __init__(self, path: str | Path):
        from tokenizers import Tokenizer

        self.bpe = Tokenizer.from_file(str(path))
        self.size = self.bpe.get_vocab_size(with_added_tokens=True)
        if self.size + BPE_OFFSET != TOKENS["system"]:
            raise ValueError(f"{path}: unexpected vocabulary size {self.size}")

    def text_ids(self, text: str) -> list[int]:
        ids = self.bpe.encode(text, add_special_tokens=False).ids
        return [i + BPE_OFFSET for i in ids]

    def chat_text_ids(self, text: str) -> list[int]:
        """Text ids with speaker labels and pause tags as their single ids."""
        out, pos = [], 0
        for m in SPECIAL_SURFACE.finditer(text):
            if m["p"] is not None:
                k = pause_bucket(float(m["p"]))
                name = f"pause:{k}" if k else None
            else:
                k = int(m["k"])
                kind = "backchannel" if m["bc"] else "speaker"
                name = f"{kind}:{k}" if 1 <= k <= 16 else None
            if name is None:
                continue
            if m.start() > pos:
                out += self.text_ids(text[pos : m.start()])
            out.append(TOKENS[name])
            pos = m.end()
        if pos < len(text):
            out += self.text_ids(text[pos:])
        return out

    def decode(self, ids) -> str:
        """Generated model ids -> text; chat specials become their typed surface."""
        out, run = [], []

        def flush():
            if run:
                out.append(self.bpe.decode(run, skip_special_tokens=False))
                run.clear()

        for i in ids:
            if BPE_OFFSET <= i < BPE_OFFSET + self.size:
                run.append(i - BPE_OFFSET)
                continue
            flush()
            out.append(special_surface(i))
        flush()
        return "".join(out)


def special_surface(token: int) -> str:
    kind, _, k = ID_NAMES.get(token, "").partition(":")
    if kind == "speaker" and k:
        return f"[speaker:{k}]"
    if kind == "backchannel":
        return f"[backchannel:speaker:{k}]"
    if kind == "pause" and k:
        return f"[pause:{PAUSE_EDGES[int(k) - 1]:g}]"
    return ""


def allowed_text_ids(kind: str) -> list[bool]:
    """Ids that may be sampled in a ``PLAIN`` answer, a ``TRANSCRIPT`` or ``RAW`` text."""
    allowed = [False] * TEXT_PAD
    first = BPE_OFFSET + 2  # not <|endoftext|>, <|pad|>
    allowed[first : TOKENS["system"]] = [True] * (TOKENS["system"] - first)
    if kind == "RAW":
        allowed[EOS] = True
        return allowed
    allowed[TOKENS["end"]] = True
    if kind == "TRANSCRIPT":
        for name, i in TOKENS.items():
            if name.startswith(("speaker:", "backchannel:", "pause:")):
                allowed[i] = True
    return allowed
