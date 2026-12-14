"""Tag-aware summation layout for the v5 duration predictor.

A token-sum predictor adds one predicted frame count per text token. Two kinds
of markup do not fit that sum:

- Scope tags (``<slow>...</slow>``) take no time themselves; they change how
  long the enclosed tokens take. The tag tokens add no frames and every token
  inside a scope is multiplied by ``exp(alpha)``, predicted from the hidden
  state of the opening tag.
- Bracket tags (``[soft breathy exhalation]``) are free-form descriptions whose
  token count says nothing about the event's length. The tokens of a closed
  ``[...]`` span are mean-pooled into one unit that predicts one frame count.

Spans are found from token ids alone: scope tags are the model's control
tokens, and bracket tokens come from the per-vocabulary code table that the
checkpoint stores (``duration_predictor.bracket_codes``).

Ported from Irodori-TTS/irodori_tts/duration_units.py. Upstream computes the
layout with batched tensor ops; here it is a straight scan over one row's valid
tokens, which is equivalent and easier to follow.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

# Bit flags of a token string's bracket characters.
BRACKET_OPEN = 1  # contains "["
BRACKET_CLOSE_FIRST = 2  # its first bracket character is "]"
BRACKET_INSIDE_AFTER = 4  # its last bracket character is "[" (a span is open after it)
BRACKET_SELF_CLOSED = 8  # contains "[" followed later by "]"


def bracket_code(token: str) -> int:
    """Bit flags (``BRACKET_*``) of the bracket characters in a token string."""
    brackets = [ch for ch in token if ch in "[]"]
    if not brackets:
        return 0
    code = 0
    if "[" in brackets:
        code |= BRACKET_OPEN
        if "]" in brackets[brackets.index("[") + 1 :]:
            code |= BRACKET_SELF_CLOSED
    if brackets[0] == "]":
        code |= BRACKET_CLOSE_FIRST
    if brackets[-1] == "[":
        code |= BRACKET_INSIDE_AFTER
    return code


def bracket_token_codes(tokenizer, vocab_size: int) -> np.ndarray:
    """Per-id bracket codes (int8, ``vocab_size``) of a HuggingFace tokenizer.

    Inference reads the table stored in the checkpoint instead; this is here to
    rebuild it, for example to verify a conversion.
    """
    tokens = tokenizer.convert_ids_to_tokens(list(range(int(vocab_size))))
    codes = np.zeros(int(vocab_size), dtype=np.int8)
    for index, token in enumerate(tokens):
        if token:
            codes[index] = bracket_code(str(token))
    if not (codes.astype(np.int32) & BRACKET_OPEN).any():
        raise ValueError("Tokenizer vocabulary has no token containing '['")
    return codes


@dataclass
class DurationTokenLayout:
    """Per valid text token of one row.

    silent: adds no frames on its own (a scope tag, or a bracket-unit member).
    unit: index of the bracket unit a token belongs to, -1 outside every unit.
    scope_source: per scope kind, the index of the enclosing opening tag, -1 if
        the token is not inside a scope of that kind.
    """

    silent: np.ndarray  # (N,) bool
    unit: np.ndarray  # (N,) int64
    scope_source: np.ndarray  # (N, K) int64

    @property
    def num_units(self) -> int:
        return (
            int(self.unit.max()) + 1 if self.unit.size and self.unit.max() >= 0 else 0
        )


def build_duration_token_layout(
    ids: Sequence[int] | np.ndarray,
    *,
    bracket_codes: np.ndarray,
    scope_pairs: Sequence[tuple[int, int]],
) -> DurationTokenLayout:
    """Layout of one row's valid token ids (no padding)."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1)
    n = int(ids.shape[0])
    num_pairs = len(scope_pairs)
    if n == 0:
        return DurationTokenLayout(
            silent=np.zeros(0, dtype=bool),
            unit=np.zeros(0, dtype=np.int64),
            scope_source=np.full((0, num_pairs), -1, dtype=np.int64),
        )

    codes = np.asarray(bracket_codes).astype(np.int64)
    codes = codes[np.clip(ids, 0, codes.shape[0] - 1)]
    has_bracket = codes != 0
    opens = (codes & BRACKET_OPEN) != 0
    close_first = (codes & BRACKET_CLOSE_FIRST) != 0
    inside_after = (codes & BRACKET_INSIDE_AFTER) != 0
    self_closed = (codes & BRACKET_SELF_CLOSED) != 0

    # Is a "[" span open just before token i? The state after the last bracket
    # token at or before i - 1 decides.
    inside_before = np.zeros(n, dtype=bool)
    last_bracket = -1
    for i in range(n):
        if last_bracket >= 0:
            inside_before[i] = bool(inside_after[last_bracket])
        if has_bracket[i]:
            last_bracket = i

    # Does the next bracket token strictly after i close the span?
    next_closes = np.zeros(n, dtype=bool)
    next_bracket = -1
    for i in range(n - 1, -1, -1):
        if next_bracket >= 0:
            next_closes[i] = bool(close_first[next_bracket])
        if has_bracket[i]:
            next_bracket = i
    closed_at_open = opens & np.where(inside_after, next_closes, self_closed)

    # Only a span that is actually closed becomes a unit.
    unit_closed = np.zeros(n, dtype=bool)
    last_open = -1
    for i in range(n):
        if opens[i]:
            last_open = i
        if last_open >= 0:
            unit_closed[i] = bool(closed_at_open[last_open])
    member = (inside_before | opens) & unit_closed

    unit = np.full(n, -1, dtype=np.int64)
    current = -1
    for i in range(n):
        if member[i]:
            if opens[i]:
                current += 1
            unit[i] = current
    silent = member.copy()

    scope_source = np.full((n, num_pairs), -1, dtype=np.int64)
    for k, (open_id, close_id) in enumerate(scope_pairs):
        depth: list[int] = []
        for i in range(n):
            token = int(ids[i])
            if token == open_id:
                depth.append(i)
                silent[i] = True
            elif token == close_id:
                # An unmatched closing tag is ignored, as upstream's clamped
                # running depth does.
                if depth:
                    depth.pop()
                silent[i] = True
            elif depth:
                # Of nested scopes of the same tag only the innermost counts.
                scope_source[i, k] = depth[-1]

    return DurationTokenLayout(silent=silent, unit=unit, scope_source=scope_source)
