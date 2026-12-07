# Copyright © 2026 Neywa Labs Inc.
# Adapted from Transformers' Apache-2.0 Cohere ASR v2 processor.
# Original implementation copyright 2026 Cohere and the HuggingFace Inc. team. All rights reserved.
# https://github.com/huggingface/transformers/tree/main/src/transformers/models/cohere_asr_v2
import json
import math
import re
import unicodedata

import numpy as np

_NO_SPACE_LANGS = {"ja", "zh"}
SPM_WORD_START = "▁"
BYTE_FALLBACK_PIECE = re.compile(r"<0x[0-9A-Fa-f]{2}>")
CTC_UNKNOWN_PIECE = "<unk>"


def ctc_spans(logits, labels, blank):
    """Viterbi CTC forced alignment, returning one frame span per target label."""
    if not labels:
        return []
    if not len(logits):
        raise ValueError("Not enough audio frames for the transcript's CTC labels")
    targets = np.full(2 * len(labels) + 1, blank, dtype=np.int32)
    targets[1::2] = labels
    frames, states = len(logits), len(targets)
    previous = np.full(states, -np.inf)
    previous[0] = logits[0, blank]
    previous[1] = logits[0, labels[0]]
    back = np.zeros((frames, states), dtype=np.int8)
    skip = np.zeros(states, dtype=bool)
    skip[2:] = (targets[2:] != blank) & (targets[2:] != targets[:-2])
    for frame in range(1, frames):
        one = np.concatenate(([-np.inf], previous[:-1]))
        two = np.concatenate(([-np.inf, -np.inf], previous[:-2]))
        two = np.where(skip, two, -np.inf)
        options = np.stack((previous, one, two))
        best = np.argmax(options, axis=0)
        back[frame] = best
        previous = options[best, np.arange(states)] + logits[frame, targets]
    state = states - 1 if previous[-1] >= previous[-2] else states - 2
    if not np.isfinite(previous[state]):
        raise ValueError("Not enough audio frames for the transcript's CTC labels")
    path = np.empty(frames, dtype=np.int32)
    for frame in range(frames - 1, -1, -1):
        path[frame] = state
        state -= int(back[frame, state])
    spans = []
    for state in range(1, states, 2):
        indices = np.flatnonzero(path == state)
        spans.append((int(indices[0]), int(indices[-1]) + 1))
    return spans


class WordAligner:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        data = json.loads(tokenizer.to_str())
        special = {x["content"] for x in data["added_tokens"] if x["special"]}
        self.vocab = {CTC_UNKNOWN_PIECE: 0}
        for i in range(tokenizer.get_vocab_size()):
            piece = tokenizer.id_to_token(i)
            if piece not in special:
                normalized = _normalize_ctc_piece(piece)
                if normalized and normalized not in self.vocab:
                    self.vocab[normalized] = len(self.vocab)

    def align(self, text, language, logits, boundary_logits, length, offset=0.0):
        row_words = []
        pieces = self.tokenizer.encode(text, add_special_tokens=False).tokens
        for group in _group_word_pieces(pieces, language):
            word = self.tokenizer.decode(
                [self.tokenizer.token_to_id(p) for p in group],
                skip_special_tokens=False,
            )
            normalized = _normalize_ctc_text(word, language=language)
            labels = []
            for piece in (
                self.tokenizer.encode(normalized, add_special_tokens=False).tokens
                if normalized
                else []
            ):
                piece = (
                    CTC_UNKNOWN_PIECE
                    if piece == "<unk>"
                    else _normalize_ctc_piece(piece)
                )
                if piece in self.vocab:
                    labels.append(self.vocab[piece])
                elif piece:
                    raise ValueError(f"Piece outside CTC vocabulary: {piece}")
            if labels:
                row_words.append((word, labels))
        labels = [label for _, word_labels in row_words for label in word_labels]
        if not labels:
            return []
        if logits.shape[-1] != len(self.vocab) + 1:
            raise ValueError("Tokenizer and word timestamp vocabulary do not match")
        spans = iter(ctc_spans(logits[: (length + 7) // 8], labels, len(self.vocab)))
        anchors = []
        for _, word_labels in row_words:
            word_spans = [next(spans) for _ in word_labels]
            anchors.append((word_spans[0][0] * 8, word_spans[-1][1] * 8))
        scores = -np.logaddexp(0.0, -boundary_logits[:length].astype(np.float64))
        scores = np.concatenate((scores, scores[-1:]))
        boundaries = _place_word_boundaries(
            scores[:, 0], scores[:, 1], anchors, 48, 0.05, 6
        )
        if boundaries is None:
            raise ValueError("No feasible word boundary alignment for this transcript")
        return [
            {
                "word": word,
                "text": word,
                "start": round(offset + start * 0.01, 3),
                "end": round(offset + end * 0.01, 3),
            }
            for (word, _), (start, end) in zip(row_words, boundaries)
        ]


def _normalize_ctc_text(
    text: str, keep_spaces: bool = True, language: str | None = None
) -> str:
    """
    Normalization of text for the word timestamp head's CTC vocabulary: NFKC, case folding, no control characters,
    punctuation or symbols except a decimal point between digits, single spaces (none in Chinese and Japanese).
    """
    keep_spaces = keep_spaces and language not in _NO_SPACE_LANGS
    text = unicodedata.normalize("NFKC", text)
    chars = []
    last_was_space = False
    for index, char in enumerate(text):
        if char.isspace():
            if keep_spaces and chars and not last_was_space:
                chars.append(" ")
                last_was_space = True
            continue
        last_was_space = False
        category = unicodedata.category(char)[0]
        if category == "C":
            continue
        if category in ("P", "S"):
            between_digits = (
                0 < index < len(text) - 1
                and text[index - 1].isdigit()
                and text[index + 1].isdigit()
            )
            # Without spaces (single pieces, Chinese and Japanese) there is no digit context: the point is kept
            if char in (".", "٫") and (between_digits or not keep_spaces):
                chars.append(".")
            continue
        chars.append(char.casefold())
    normalized = "".join(chars).strip()
    return normalized if keep_spaces else normalized.replace(" ", "")


def _normalize_ctc_piece(piece: str) -> str:
    """A tokenizer piece as a piece of the word timestamp head's CTC vocabulary ("" if nothing is left)."""
    if BYTE_FALLBACK_PIECE.fullmatch(piece):
        return piece
    prefix = SPM_WORD_START if piece.startswith(SPM_WORD_START) else ""
    body = _normalize_ctc_text(piece[len(prefix) :], keep_spaces=False)
    return prefix + body if body else ""


def _group_word_pieces(pieces: list[str], language: str) -> list[list[str]]:
    """Tokenizer pieces grouped into words (a word starts with "▁"); in Chinese and Japanese, one piece each."""
    if language in _NO_SPACE_LANGS:
        return [[piece] for piece in pieces]
    words = []
    for piece in pieces:
        if words and not piece.startswith(SPM_WORD_START):
            words[-1].append(piece)
        else:
            words.append([piece])
    return words


def _place_word_boundaries(
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    anchors: list[tuple[float, float]],
    window: float,
    penalty: float,
    min_duration: int,
) -> list[tuple[int, int]] | None:
    """
    Dynamic program which places the start and end of every word, `start_1 < end_1 <= start_2 < end_2 <= ...` with each
    word at least `min_duration` frames long, each boundary within `window` frames of its anchor, maximizing the sum of
    the boundary scores minus `penalty` per frame away from the anchors. Returns the frame indices, or `None` if no
    placement satisfies the constraints.
    """
    if not anchors:
        return []
    num_positions = len(start_scores)
    unreachable = -1e18
    previous_start = previous_values = previous_best = previous_best_index = None
    backpointers = []
    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        low = int(max(0, math.floor(anchor - window)))
        high = int(min(num_positions - 1, math.ceil(anchor + window)))
        if low > high:
            return None
        positions = np.arange(low, high + 1)
        scores = (start_scores if boundary % 2 == 0 else end_scores)[
            low : high + 1
        ] - penalty * np.abs(positions - anchor)
        if previous_values is None:
            values = scores
            backpointers.append(None)
        else:
            # an end comes at least `min_duration` frames after its start, a start no earlier than the previous end
            gap = min_duration if boundary % 2 == 1 else 0
            latest = (
                np.minimum(positions - gap, previous_start + len(previous_values) - 1)
                - previous_start
            )
            reachable = latest >= 0
            latest = np.clip(latest, 0, None)
            best = np.where(reachable, previous_best[latest], unreachable)
            values = np.where(best > unreachable / 2, scores + best, unreachable)
            backpointers.append(
                (previous_start, np.where(reachable, previous_best_index[latest], 0))
            )
        if values.max() < unreachable / 2:
            return None
        previous_start, previous_values = low, values
        previous_best = np.maximum.accumulate(values)
        # among equal running maxima, the latest position
        indices = np.arange(len(values))
        previous_best_index = np.maximum.accumulate(
            np.where(values >= previous_best, indices, 0)
        )

    position = previous_start + int(np.argmax(previous_values))
    path = [position]
    window_start = previous_start
    for boundary in range(2 * len(anchors) - 1, 0, -1):
        start, index = backpointers[boundary]
        position = start + int(index[position - window_start])
        window_start = start
        path.append(position)
    path.reverse()
    return [(path[2 * word], path[2 * word + 1]) for word in range(len(anchors))]


def _is_chinese_or_japanese_char(char: str) -> bool:
    """
    Return True for CJK ideographs, in the ranges of Qwen3 ASR's `_is_cjk_char`, and for Japanese kana: hiragana,
    katakana and its phonetic extensions, halfwidth katakana.
    """
    codepoint = ord(char)
    return (
        (0x4E00 <= codepoint <= 0x9FFF)
        or (0x3400 <= codepoint <= 0x4DBF)
        or (0x20000 <= codepoint <= 0x2A6DF)
        or (0x2A700 <= codepoint <= 0x2B73F)
        or (0x2B740 <= codepoint <= 0x2B81F)
        or (0x2B820 <= codepoint <= 0x2CEAF)
        or (0xF900 <= codepoint <= 0xFAFF)
        or (0x2F800 <= codepoint <= 0x2FA1F)
        or (0x3040 <= codepoint <= 0x30FF)
        or (0x31F0 <= codepoint <= 0x31FF)
        or (0xFF66 <= codepoint <= 0xFF9F)
    )


def _is_chinese_or_japanese_script(text: str) -> bool:
    """
    Whether most letters of `text` are Chinese characters or kana: a naive guess of Chinese and Japanese, which are
    written without spaces, for `language="auto"`, under which the model doesn't output the language it detected.
    """
    letters = [char for char in text if unicodedata.category(char).startswith("L")]
    return 2 * sum(_is_chinese_or_japanese_char(char) for char in letters) > len(
        letters
    )
