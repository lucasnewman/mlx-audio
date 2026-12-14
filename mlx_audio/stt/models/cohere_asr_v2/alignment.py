# Copyright © 2026 Neywa Labs Inc.
# Adapted from Transformers' Apache-2.0 Cohere ASR v2 processor.
import json
import math
import re
import unicodedata
import warnings
from itertools import pairwise

from .ctc_align import ctc_forced_align, merge_tokens
from tokenizers.pre_tokenizers import Metaspace

import numpy as np

_NO_SPACE_LANGS = {"ja", "zh"}
SPM_WORD_START = "▁"
BYTE_FALLBACK_PIECE = re.compile(r"<0x[0-9A-Fa-f]{2}>")
CTC_UNKNOWN_PIECE = "<unk>"
QUIET_FRAME_SECONDS = 0.01
QUIET_MIN_DURATION = 2.5
QUIET_EDGE_MIN_DURATION = 0.1
QUIET_NOTCH_WINDOW_SECONDS = 0.25
QUIET_NOTCH_LEVEL_PERCENTILE = 90
QUIET_NOTCH_LEVEL_RATIO = 0.2
QUIET_NOTCH_MIN_DURATION = 0.04
QUIET_NOTCH_MAX_DURATION = 0.30
QUIET_NOTCH_MAX_AFTER_PREVIOUS = 0.10
QUIET_NOTCH_MIN_VOICED_FRACTION = 0.25
QUIET_NOTCH_MIN_VOICED_DURATION = 0.30
QUIET_NOTCH_VOICED_DB = -45.0
QUIET_NOTCH_MIN_WORD_DURATION = 0.40
QUIET_NOTCH_MIN_PULLBACK = 0.20
QUIET_NOTCH_MAX_PULLBACK = 1.0
QUIET_NOTCH_MAX_DURATION_RATIO = 2.5
NUMERIC_WORD = re.compile(r"^\d[\d.,]*$")
COMPRESSED_WORD_MAX_DURATION = 0.12
COMPRESSED_WORD_NEXT_MIN_DURATION = 0.30
COMPRESSED_WORD_MAX_GAP = 0.15
COMPRESSED_WORD_MIN_COMBINED = 0.40
COMPRESSED_WORD_NOTCH_EDGE_MARGIN = 0.05
COMPRESSED_WORD_MIN_SWALLOWED = 0.10
COMPRESSED_WORD_MIN_NEW_DURATION = 0.15
COMPRESSED_WORD_MIN_NEXT_DURATION = 0.05
ORPHANED_REPEAT_MAX_DURATION = 0.15
ORPHANED_REPEAT_MIN_GAP = 0.35
ORPHANED_REPEAT_MIN_NEXT_DURATION = 0.50
ORPHANED_REPEAT_MIN_PART_DURATION = 0.12
FUNCTION_WORDS = frozenset(
    "a an the and or but if in on at to of for from by with as is are was were "
    "be been being it its he she they them his her their our your my we you i "
    "this that these those there here what which who whom whose when where why "
    "how not no yes do does did done can could may might must shall should will "
    "would have has had".split()
)
SILENCE_EDGE_MARGIN = 0.75
SILENCE_CUT_EDGE_MIN_DURATION = 1.0
SILENCE_CUT_SEARCH_WORDS = 8
SILENCE_CUT_SCORE_MARGIN = 20.0
SILENCE_REALIGN_CONTEXT_WORDS = 3
SILENCE_EDGE_CONTEXT_WORDS = 5
CHUNK_TAIL_CONTEXT_WORDS = 8
CHUNK_TAIL_MIN_WORD_DURATION = 0.12
CHUNK_TAIL_MIN_LOCAL_DURATION = 0.15
CHUNK_TAIL_MIN_DURATION_GAIN = 0.25
CHUNK_PREFIX_ALIGNMENT_TOLERANCE = 0.25
CHUNK_PREFIX_STABLE_WORDS = 2
TAIL_TRIM_MIN_GAP = 0.5
TAIL_TRIM_MARGIN = 0.02
TAIL_TRIM_MIN_WORD_DURATION = 0.3
HEAD_TRIM_MIN_GAP = 0.5
HEAD_TRIM_MARGIN = 0.02
HEAD_TRIM_MIN_WORD_DURATION = 0.3
HEAD_TRIM_QUIET_DB = -55.0


def ctc_spans(logits, labels, blank, *, split=1):
    """Viterbi CTC alignment with each logit frame scored over `split` steps."""
    if not labels:
        return []
    if not len(logits):
        raise ValueError("Not enough audio frames for the transcript's CTC labels")
    targets = np.full(2 * len(labels) + 1, blank, dtype=np.int32)
    targets[1::2] = labels
    frames, states = len(logits) * split, len(targets)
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
        previous = options[best, np.arange(states)] + logits[frame // split, targets]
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
    def __init__(self, tokenizer, subsampling_factor: int = 8,
                 hop_duration: float = 0.01, window: int = 48,
                 penalty: float = 0.05, min_duration: int = 6,
                 alignment_tokenizer=None):
        self.tokenizer = tokenizer
        self.alignment_tokenizer = alignment_tokenizer
        self.subsampling_factor = subsampling_factor
        self.hop_duration = hop_duration
        self.window = window
        self.penalty = penalty
        self.min_duration = min_duration
        if alignment_tokenizer is not None:
            self.blank = alignment_tokenizer.token_to_id(SPM_WORD_START)
            if self.blank is None:
                raise ValueError("Alignment tokenizer has no CTC blank token ▁")
            self.vocab = None
            return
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
            if self.alignment_tokenizer is not None:
                labels = [
                    label
                    for label in self.alignment_tokenizer.encode(
                        normalized, add_special_tokens=False
                    ).ids
                    if label != self.blank
                ]
            else:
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
        expected_vocab = (
            self.blank + 1
            if self.alignment_tokenizer is not None
            else len(self.vocab) + 1
        )
        if logits.shape[-1] != expected_vocab:
            raise ValueError("Tokenizer and word timestamp vocabulary do not match")
        logits = logits[: -(-length // self.subsampling_factor)]
        # CTC needs a blank between adjacent equal labels. For fast speech,
        # try two steps per frame without duplicating the full logits array.
        required = len(labels) + sum(a == b for a, b in pairwise(labels))
        if required > 2 * len(logits):
            warnings.warn(
                f"Not enough CTC frames for word timestamps at {offset:.2f}s",
                stacklevel=2,
            )
            return []
        split = 2 if required > len(logits) else 1
        step = self.subsampling_factor // split
        spans = iter(ctc_spans(logits, labels, expected_vocab - 1, split=split))
        anchors = []
        for _, word_labels in row_words:
            word_spans = [next(spans) for _ in word_labels]
            anchors.append((word_spans[0][0] * step, word_spans[-1][1] * step))
        scores = -np.logaddexp(0.0, -boundary_logits[:length].astype(np.float64))
        scores = np.concatenate((scores, scores[-1:]))
        boundaries = _place_word_boundaries(
            scores[:, 0], scores[:, 1], anchors,
            self.window, self.penalty, self.min_duration,
        )
        if boundaries is None:
            # Keep the CTC times if the minimum word durations do not fit.
            if anchors[-1][0] >= length:
                warnings.warn(
                    f"Last word starts in padding for segment at {offset:.2f}s",
                    stacklevel=2,
                )
                return []
            boundaries = [(start, min(end, length)) for start, end in anchors]
        return [
            {
                "word": word,
                "text": word,
                "start": round(offset + start * self.hop_duration, 3),
                "end": round(offset + end * self.hop_duration, 3),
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
    """Group by word starts, or by decoded piece in Chinese and Japanese."""
    no_space = language in _NO_SPACE_LANGS
    words = []
    for piece in pieces:
        if no_space:
            # UTF-8 continuation bytes belong to the same character as the lead byte.
            continuation = BYTE_FALLBACK_PIECE.fullmatch(piece) and (
                0x80 <= int(piece[3:5], 16) < 0xC0
            )
        else:
            continuation = not piece.startswith(SPM_WORD_START)
        if words and continuation:
            words[-1].append(piece)
        else:
            words.append([piece])
    return words


def _place_word_boundaries(
    start_scores: np.ndarray,
    end_scores: np.ndarray,
    anchors: list[tuple[float, float]],
    window: float | list[float],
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
    windows = [window] * len(anchors) if np.isscalar(window) else window
    if len(windows) != len(anchors):
        raise ValueError("One boundary window is required per word anchor")
    num_positions = len(start_scores)
    unreachable = -1e18
    previous_start = previous_values = previous_best = previous_best_index = None
    backpointers = []
    for boundary in range(2 * len(anchors)):
        anchor = anchors[boundary // 2][boundary % 2]
        word_window = windows[boundary // 2]
        low = int(max(0, math.floor(anchor - word_window)))
        high = int(min(num_positions - 1, math.ceil(anchor + word_window)))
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


def _detect_quiet_spans(
    waveform, sample_rate: int, min_duration: float = QUIET_MIN_DURATION
):
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if not len(waveform):
        return []
    frame_samples = max(1, round(sample_rate * QUIET_FRAME_SECONDS))
    frame_count = len(waveform) // frame_samples
    if not frame_count:
        return []
    frames = waveform[: frame_count * frame_samples].reshape(frame_count, frame_samples)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    threshold = max(1e-4, float(np.sqrt(np.mean(waveform * waveform))) * 0.02)
    quiet = rms < threshold
    spans, start = [], None
    for index, is_quiet in enumerate(np.append(quiet, False)):
        if is_quiet and start is None:
            start = index
        elif not is_quiet and start is not None:
            if (index - start) * QUIET_FRAME_SECONDS >= min_duration:
                spans.append(
                    (start * QUIET_FRAME_SECONDS, index * QUIET_FRAME_SECONDS)
                )
            start = None
    return spans


def _frame_rms(waveform, sample_rate: int) -> np.ndarray:
    """Per-10ms RMS amplitude, used by the short internal-notch detector."""
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    frame_samples = max(1, round(sample_rate * QUIET_FRAME_SECONDS))
    frame_count = len(waveform) // frame_samples
    if not frame_count:
        return np.zeros(0, dtype=np.float32)
    frames = waveform[: frame_count * frame_samples].reshape(
        frame_count, frame_samples
    )
    return np.sqrt(np.mean(frames * frames, axis=1)).astype(np.float32)


def _quiet_notch_spans(frame_rms: np.ndarray):
    """Short low-energy runs relative to the surrounding speech level.

    Unlike :func:`_detect_quiet_spans`, which uses an absolute fraction of the
    whole chunk's RMS, this tracks a local 90th-percentile speech level so that
    a 50-100 ms inter-word notch is visible even when the chunk also contains
    loud speech.  Returns the spans in seconds.
    """
    frame_rms = np.asarray(frame_rms, dtype=np.float32).reshape(-1)
    if len(frame_rms) < 3:
        return []
    half = max(1, round(QUIET_NOTCH_WINDOW_SECONDS / QUIET_FRAME_SECONDS / 2))
    padded = np.pad(frame_rms, (half, half), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * half + 1)
    level = np.percentile(windows, QUIET_NOTCH_LEVEL_PERCENTILE, axis=1)
    quiet = frame_rms < np.maximum(level * QUIET_NOTCH_LEVEL_RATIO, 1e-4)
    spans, start = [], None
    for index, is_quiet in enumerate(np.append(quiet, False)):
        if is_quiet and start is None:
            start = index
        elif not is_quiet and start is not None:
            duration = (index - start) * QUIET_FRAME_SECONDS
            if QUIET_NOTCH_MIN_DURATION <= duration <= QUIET_NOTCH_MAX_DURATION:
                spans.append(
                    (start * QUIET_FRAME_SECONDS, index * QUIET_FRAME_SECONDS)
                )
            start = None
    return spans


def _is_numeric_word(word: str) -> bool:
    return bool(NUMERIC_WORD.fullmatch(word.strip(".,!?;:'\"()[]")))


def _is_function_word(word: str) -> bool:
    return word.casefold().strip(".,!?;:'\"()[]") in FUNCTION_WORDS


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


class ReferenceAligner:
    """Faithful numpy port of the official alignment driver.

    Mirrors transformers ``models/cohere_asr_v2/processing_cohere_asr_v2.py``
    (``CohereAsrV2Processor.align_word_timestamps`` and friends): CTC forced
    alignment over the word-timestamp head (``ctc_align.ctc_forced_align`` +
    ``merge_tokens`` in place of ``torchaudio.functional``), fast-speech frame
    splitting, word-boundary refinement on the boundary head, cross-chunk label
    alignment for long audio, and ``unaligned_words`` / ``alignment_error``
    reporting instead of raising.

    Differences from the old per-chunk ``WordAligner`` (all bug fixes):
      * chunks are aligned as one sequence (the old per-chunk DP mis-placed
        words at chunk boundaries and long silences);
      * boundary window / penalty / min duration are parameters, not hardcoded;
      * words that cannot be timed are reported, not fatal.
    """

    def __init__(self, tokenizer, window: int = 48, penalty: float = 0.05,
                 min_duration: int = 6, subsampling_factor: int = 8,
                 hop_duration: float = 0.01, alignment_tokenizer=None):
        self._inner = WordAligner(tokenizer, alignment_tokenizer=alignment_tokenizer)
        self.tokenizer = tokenizer
        self.alignment_tokenizer = alignment_tokenizer
        self.vocab = self._inner.vocab
        self.blank = self._inner.blank if alignment_tokenizer is not None else len(self.vocab)
        self.window = window
        self.penalty = penalty
        self.min_duration = min_duration
        self.subsampling_factor = subsampling_factor
        self.hop_duration = hop_duration

    # ── targets ────────────────────────────────────────────────────────
    def _split_words(self, text: str, no_space: bool) -> list[str]:
        if no_space:
            encoded = self.tokenizer.encode(text, add_special_tokens=False)
            return [
                self.tokenizer.decode([token_id], skip_special_tokens=False)
                for token_id in encoded.ids
            ]
        else:
            normalizer = getattr(self.tokenizer, "normalizer", None)
            normalized = normalizer.normalize_str(text) if normalizer else text
            pieces = [
                piece
                for piece, _ in Metaspace(
                    replacement=SPM_WORD_START,
                    prepend_scheme="never",
                    split=True,
                ).pre_tokenize_str(normalized)
            ]
        return [piece.removeprefix(SPM_WORD_START) for piece in pieces]

    def _map_to_ctc_labels(self, text: str, no_space: bool):
        words = []
        for word in self._split_words(text, no_space):
            normalized = unicodedata.normalize("NFKC", word).casefold()
            if self.alignment_tokenizer is not None:
                labels = [
                    label
                    for label in self.alignment_tokenizer.encode(
                        normalized, add_special_tokens=False
                    ).ids
                    if label != self.blank
                ]
            else:
                labels = []
                for piece in (
                    self.tokenizer.encode(normalized, add_special_tokens=False).tokens
                    if normalized else []
                ):
                    piece = CTC_UNKNOWN_PIECE if piece == "<unk>" else _normalize_ctc_piece(piece)
                    if piece in self.vocab:
                        labels.append(self.vocab[piece])
            words.append((word, labels))
        return words

    def _alignment_targets(self, text: str, language):
        no_space = _is_chinese_or_japanese_script(text) if language is None else (
            language in ("ja", "zh"))
        words = self._map_to_ctc_labels(text, no_space)
        labels = [label for _, word_labels in words for label in word_labels]
        repeats = sum(a == b for a, b in zip(labels, labels[1:]))
        return words, labels, repeats

    # ── per-row CTC ────────────────────────────────────────────────────
    def _align_row_spans(self, labels: list[int], repeats: int, ctc: np.ndarray,
                         length: int):
        """Head-frame spans of the labels, or (None, error)."""
        if ctc.shape[-1] != self.blank + 1:
            raise ValueError("Tokenizer and word timestamp vocabulary do not match")
        head_frames = -(-length // self.subsampling_factor)
        for split in (1, 2):
            if head_frames * split >= len(labels) + repeats:
                break
        else:
            return None, (
                f"{head_frames} frames are too few for {len(labels)} CTC labels with "
                f"{repeats} adjacent repeats, even with each frame split in two."
            )
        log_probs = _log_softmax(ctc[:head_frames])
        if split > 1:
            log_probs = np.repeat(log_probs, split, axis=0)
        frame_labels, _ = ctc_forced_align(
            log_probs, np.asarray(labels), self.blank, require_complete=True
        )
        spans = merge_tokens(frame_labels, np.zeros(len(frame_labels)), self.blank)
        step = self.subsampling_factor // split
        return [(s * step, e * step) for s, e in spans], None

    def _time_words(self, words, label_spans, boundary: np.ndarray, length: int):
        """Word start/end seconds: CTC spans refined by the boundary head."""
        hop = self.hop_duration
        spans = iter(label_spans)
        word_spans = []
        if not any(word_labels for _, word_labels in words):
            return [], None
        for _, word_labels in words:
            got = [next(spans) for _ in word_labels]
            if got:
                word_spans.append((got[0][0], got[-1][1]))
        ctc_timed = [(s * hop, min(e, length) * hop) for s, e in word_spans]
        if boundary is None:
            return ctc_timed, None
        scores = -np.logaddexp(0.0, -boundary[:length].astype(np.float64))
        scores = np.concatenate((scores, scores[-1:]))
        windows = [
            self.window + 2 * self.subsampling_factor
            if end - start <= self.subsampling_factor
            else self.window
            for start, end in word_spans
        ]
        boundaries = _place_word_boundaries(
            scores[:, 0], scores[:, 1], list(word_spans),
            window=windows, penalty=self.penalty,
            min_duration=self.min_duration,
        )
        if boundaries is None:
            return ctc_timed, (
                f"Infeasible word boundary placement: {len(word_spans)} words in "
                f"{length} spectrogram frames with min_duration={self.min_duration} "
                f"and window={self.window}; keeping the word timestamp head's times."
            )
        return [(bs * hop, be * hop) for bs, be in boundaries], None

    # ── cross-chunk ────────────────────────────────────────────────────
    def align_across(self, text: str, language, chunks: list[dict]):
        """Time one transcript over the chunks of one audio.

        ``chunks`` entries: ``ctc`` (T_head, V) raw logits, ``boundary`` (L, 2)
        logits, ``length`` spectrogram frames, ``offset`` seconds, ``text``.
        Returns ``(timed_words, unaligned_words, error)``; timed words carry
        global seconds.
        """
        words, labels, repeats = self._alignment_targets(text, language)
        if not labels:
            return [], [], None

        if len(chunks) == 1:
            chunk = chunks[0]
            label_spans, error = self._align_row_spans(
                labels, repeats, chunk["ctc"], chunk["length"]
            )
            if label_spans is None:
                unaligned = [
                    {"text": word, "index": index}
                    for index, (word, word_labels) in enumerate(
                        (item for item in words if item[1])
                    )
                ]
                return [], unaligned, error
            timed, error = self._time_words(
                words,
                label_spans,
                chunk["boundary"][: chunk["length"]],
                chunk["length"],
            )
            timed = [
                (word, chunk["offset"] + start, chunk["offset"] + end)
                for (word, _), (start, end) in zip(
                    (item for item in words if item[1]), timed
                )
            ]
            return self._refine_internal_silences(
                words, timed, chunks, language
            ), [], error

        if not chunks:
            timeable = [word for word, word_labels in words if word_labels]
            return [], [
                {"text": word, "index": index}
                for index, word in enumerate(timeable)
            ], "No audio frames are available for CTC alignment."

        num_frames = [-(-c["length"] // self.subsampling_factor) for c in chunks]
        lengths = [c["length"] for c in chunks]
        spans = self._align_labels_across_chunks(labels, num_frames, chunks)
        kept_words, kept_labels = [], 0
        for word, word_labels in words:
            if not word_labels:
                continue  # punctuation-only words are neither timed nor unaligned
            if kept_labels + len(word_labels) > len(spans):
                break
            kept_words.append((word, word_labels))
            kept_labels += len(word_labels)
        timeable = [w for w, wl in words if wl]
        unaligned = [{"text": w, "index": i}
                     for i, w in enumerate(timeable) if i >= sum(1 for _, wl in kept_words if wl)]
        label_spans = self._spectrogram_spans(
            spans[:kept_labels], lengths, num_frames
        )
        boundary = np.concatenate(
            [c["boundary"][: c["length"]] for c in chunks]
        ) if chunks else np.zeros((0, 2))
        timed_rel, error = self._time_words(kept_words, label_spans, boundary, sum(lengths))
        timed = [
            (w, self._chunk_time(s, chunks, lengths), self._chunk_time(e, chunks, lengths))
            for (w, _), (s, e) in zip(kept_words, timed_rel)
        ]
        timed = self._refine_internal_silences(words, timed, chunks, language)
        if unaligned:
            leftover = (f"The last {len(unaligned)} words of the text could not be "
                        "aligned; it may not match the audio.")
            error = leftover if error is None else f"{leftover} {error}"
        return timed, unaligned, error

    def _refine_internal_silences(self, words, timed, chunks, language):
        if not timed:
            return timed
        timeable_words = [(word, labels) for word, labels in words if labels]
        if len(timed) != len(timeable_words):
            return timed
        refined = list(timed)
        word_offset = 0
        for chunk in chunks:
            chunk_words, _, _ = self._alignment_targets(
                chunk.get("text", ""), language
            )
            chunk_words = [(word, labels) for word, labels in chunk_words if labels]
            count = len(chunk_words)
            if not count:
                continue
            global_words = timeable_words[word_offset : word_offset + count]
            if len(global_words) != count or any(
                local[0] != aligned[0]
                for local, aligned in zip(chunk_words, global_words)
            ):
                word_offset += count
                continue
            chunk_timed = refined[word_offset : word_offset + count]
            if len(chunk_timed) != count:
                break
            self._refine_chunk_prefix_alignment(
                chunk, chunk_words, chunk_timed
            )
            refined[word_offset : word_offset + count] = chunk_timed
            updates = self._resegment_chunk_silences(
                chunk, chunk_words, chunk_timed
            )
            for index, value in updates.items():
                refined[word_offset + index] = value
            chunk_timed = refined[word_offset : word_offset + count]
            self._refine_chunk_quiet_onsets(chunk, chunk_timed)
            self._refine_compressed_word_splits(chunk, chunk_timed)
            self._refine_orphaned_repeat_words(chunk, chunk_timed)
            self._trim_word_heads_at_silence(chunk, chunk_timed)
            refined[word_offset : word_offset + count] = chunk_timed
            word_offset += count
        refined = self._refine_chunk_tail_alignment(
            timeable_words, refined, chunks, language
        )
        refined = self._refine_chunk_edge_silences(
            timeable_words, refined, chunks, language
        )
        return self._trim_word_tails_at_silence(refined, chunks)

    def _trim_word_tails_at_silence(self, timed, chunks):
        """Trim a chunk-tail word that swallowed the pause before the cut.

        The cross-chunk CTC pass can stretch the last word of a chunk to the
        chunk edge even when the speaker stopped several seconds earlier
        (``Portuguese.`` followed by a 3.4 s pause is a real example).  When
        the word ends more than ``TAIL_TRIM_MIN_GAP`` seconds after its last
        voiced frame, move the end back to that frame.  The threshold leaves
        ordinary trailing breath untouched.
        """
        if not timed or not chunks:
            return timed
        threshold = 10.0 ** (QUIET_NOTCH_VOICED_DB / 20.0)
        refined = list(timed)
        for chunk in chunks:
            frame_rms = chunk.get("frame_rms")
            if frame_rms is None or len(frame_rms) < 3:
                continue
            offset = chunk.get("offset", 0.0)
            chunk_end = offset + chunk["length"] * self.hop_duration
            for index, (word, start, end) in enumerate(refined):
                if end <= start or end <= offset or end > chunk_end + 1e-6:
                    continue
                left = max(
                    0, int(round((start - offset) / QUIET_FRAME_SECONDS))
                )
                right = min(
                    len(frame_rms),
                    int(round((end - offset) / QUIET_FRAME_SECONDS)),
                )
                if right - left < 3:
                    continue
                voiced = np.flatnonzero(frame_rms[left:right] > threshold)
                if not len(voiced):
                    continue
                voiced_end = (
                    offset + (left + int(voiced[-1]) + 1) * QUIET_FRAME_SECONDS
                )
                if end - voiced_end < TAIL_TRIM_MIN_GAP:
                    continue
                new_end = min(end, voiced_end + TAIL_TRIM_MARGIN)
                if new_end - start < TAIL_TRIM_MIN_WORD_DURATION:
                    continue
                refined[index] = (word, start, new_end)
        return refined

    def _trim_word_heads_at_silence(self, chunk, timed):
        """Pull a word start forward across a long leading silence.

        A word label can start at the previous word's end and swallow a
        multi-second pause (``Blizzards`` after ``Blizzard country`` is a real
        example).  Only a sustained leading quiet run is trimmed, so soft
        fricatives such as the ``F`` in ``Fun`` are left alone.
        """
        frame_rms = chunk.get("frame_rms")
        if frame_rms is None or len(frame_rms) < 3:
            return
        offset = chunk.get("offset", 0.0)
        quiet_level = 10.0 ** (HEAD_TRIM_QUIET_DB / 20.0)
        voiced_level = 10.0 ** (QUIET_NOTCH_VOICED_DB / 20.0)
        quiet = frame_rms < quiet_level
        voiced = frame_rms > voiced_level
        chunk_end = offset + len(frame_rms) * QUIET_FRAME_SECONDS
        for index, (word, start, end) in enumerate(timed):
            if end <= start or start < offset or start >= chunk_end:
                continue
            left = int(round((start - offset) / QUIET_FRAME_SECONDS))
            right = min(
                len(frame_rms),
                int(round((end - offset) / QUIET_FRAME_SECONDS)),
            )
            if right - left < 3:
                continue
            run = 0
            while left + run < right and quiet[left + run]:
                run += 1
            if run * QUIET_FRAME_SECONDS < HEAD_TRIM_MIN_GAP:
                continue
            position = left + run
            while position < right and not voiced[position]:
                position += 1
            if position >= right:
                continue
            new_start = (
                offset + position * QUIET_FRAME_SECONDS - HEAD_TRIM_MARGIN
            )
            if new_start - start < HEAD_TRIM_MIN_GAP:
                continue
            if end - new_start < HEAD_TRIM_MIN_WORD_DURATION:
                continue
            timed[index] = (word, new_start, end)

    def _chunk_word_ranges(self, words, chunks, language):
        """Return `(first_word, chunk_words)` for each chunk, or `None` if the
        chunks' texts do not concatenate to `words`."""
        chunk_ranges = []
        word_offset = 0
        for chunk in chunks:
            chunk_words, _, _ = self._alignment_targets(
                chunk.get("text", ""), language
            )
            chunk_words = [(word, labels) for word, labels in chunk_words if labels]
            word_end = word_offset + len(chunk_words)
            if word_end > len(words) or any(
                words[word_offset + index][0] != word
                for index, (word, _) in enumerate(chunk_words)
            ):
                return None
            chunk_ranges.append((word_offset, chunk_words))
            word_offset = word_end
        if word_offset != len(words):
            return None
        return chunk_ranges

    def _refine_chunk_tail_alignment(self, words, timed, chunks, language):
        """Replace a compressed cross-chunk tail with the chunk-local alignment.

        When the blank-on-both-sides cut at a chunk boundary is not available,
        the global CTC pass can pull the next chunk's labels into the previous
        chunk's tail.  The last words then collapse (the ``strong poison``
        boundary is a real example: ``strong`` gets 60 ms and ``poison`` starts
        0.62 s early).  The chunk-local row alignment is authoritative for the
        words that belong to the chunk, so use it when the cross-chunk tail is
        materially shorter and at least one tail word was squeezed.
        """
        if len(chunks) < 2 or not timed:
            return timed
        chunk_ranges = self._chunk_word_ranges(words, chunks, language)
        if chunk_ranges is None:
            return timed

        refined = list(timed)
        for chunk_index in range(len(chunks) - 1):
            chunk = chunks[chunk_index]
            first_word, chunk_words = chunk_ranges[chunk_index]
            if not chunk_words:
                continue
            labels = [
                label for _, word_labels in chunk_words for label in word_labels
            ]
            repeats = sum(
                left == right for left, right in zip(labels, labels[1:])
            )
            label_spans, _ = self._align_row_spans(
                labels, repeats, chunk["ctc"], chunk["length"]
            )
            if label_spans is None:
                continue
            local_timed, _ = self._time_words(
                chunk_words,
                label_spans,
                chunk["boundary"][: chunk["length"]],
                chunk["length"],
            )
            if len(local_timed) != len(chunk_words):
                continue

            tail_start = max(0, len(chunk_words) - CHUNK_TAIL_CONTEXT_WORDS)
            cross = refined[
                first_word + tail_start : first_word + len(chunk_words)
            ]
            local = local_timed[tail_start:]
            if not cross or len(cross) != len(local):
                continue
            cross_duration = cross[-1][2] - cross[0][1]
            local_duration = local[-1][1] - local[0][0]
            if local_duration - cross_duration < CHUNK_TAIL_MIN_DURATION_GAIN:
                continue

            replace_from = next(
                (
                    index
                    for index, ((_, old_start, old_end), (start, end)) in enumerate(
                        zip(cross, local)
                    )
                    if old_end - old_start < CHUNK_TAIL_MIN_WORD_DURATION
                    and end - start >= CHUNK_TAIL_MIN_LOCAL_DURATION
                ),
                None,
            )
            if replace_from is None:
                replace_from = next(
                    (
                        index
                        for index, ((_, old_start, _), (start, _)) in enumerate(
                            zip(cross, local)
                        )
                        if abs(start - (old_start - chunk["offset"])) > 0.25
                    ),
                    None,
                )
            if replace_from is None:
                continue

            offset = chunk["offset"]
            chunk_end = offset + chunk["length"] * self.hop_duration
            previous_end = (
                refined[first_word + tail_start + replace_from - 1][2]
                if tail_start + replace_from > 0
                else offset
            )
            for index in range(tail_start + replace_from, len(chunk_words)):
                start, end = local_timed[index]
                start += offset
                end += offset
                if start < previous_end - 0.05 or end > chunk_end + 0.05:
                    break
                refined[first_word + index] = (chunk_words[index][0], start, end)
                previous_end = end
        return refined

    def _refine_chunk_edge_silences(self, words, timed, chunks, language):
        chunk_ranges = self._chunk_word_ranges(words, chunks, language)
        if chunk_ranges is None:
            return timed

        refined = list(timed)
        for chunk_index in range(len(chunks) - 1):
            left, right = chunks[chunk_index : chunk_index + 2]
            left_duration = left["length"] * self.hop_duration
            left_spans = left.get(
                "edge_silence_spans", left.get("silence_spans", ())
            )
            right_spans = right.get(
                "edge_silence_spans", right.get("silence_spans", ())
            )
            tail = [
                (start, end)
                for start, end in left_spans
                if end >= left_duration - 0.12
            ]
            head = [
                (start, end) for start, end in right_spans if start <= 0.12
            ]
            if not tail or not head:
                continue
            gap_start = left["offset"] + min(start for start, _ in tail)
            gap_end = right["offset"] + max(end for _, end in head)
            if gap_end - gap_start < 0.4:
                continue

            for current_index, edge in (
                (chunk_index, "tail"),
                (chunk_index + 1, "head"),
            ):
                chunk = chunks[current_index]
                first_word, chunk_words = chunk_ranges[current_index]
                if not chunk_words:
                    continue
                labels = [
                    label for _, word_labels in chunk_words for label in word_labels
                ]
                repeats = sum(
                    left_label == right_label
                    for left_label, right_label in zip(labels, labels[1:])
                )
                label_spans, _ = self._align_row_spans(
                    labels, repeats, chunk["ctc"], chunk["length"]
                )
                if label_spans is None:
                    continue
                local_timed, _ = self._time_words(
                    chunk_words,
                    label_spans,
                    chunk["boundary"][: chunk["length"]],
                    chunk["length"],
                )
                affected = []
                for index in range(len(chunk_words)):
                    _, start, _ = refined[first_word + index]
                    if gap_start - 0.15 <= start <= gap_end + 0.15:
                        affected.append(index)
                if not affected:
                    continue
                first_affected = min(affected)
                last_affected = min(
                    len(chunk_words), first_affected + SILENCE_EDGE_CONTEXT_WORDS
                )
                for index in range(first_affected, last_affected):
                    word, old_start, old_end = refined[first_word + index]
                    start, end = local_timed[index]
                    start += chunk["offset"]
                    end += chunk["offset"]
                    stays_on_side = (
                        end <= gap_start + 0.15
                        if edge == "tail"
                        else start >= gap_end - 0.15
                    )
                    drift = max(abs(start - old_start), abs(end - old_end))
                    if stays_on_side and drift > 0.25:
                        refined[first_word + index] = (word, start, end)
        return refined

    def _refine_chunk_prefix_alignment(self, chunk, words, timed):
        """Replace a leaked cross-chunk prefix with its local row alignment."""
        offset = chunk["offset"]
        first_leaked = next(
            (
                index
                for index, (_, start, _) in enumerate(timed)
                if start < offset - self.hop_duration
            ),
            None,
        )
        if first_leaked is None:
            return

        labels = [label for _, word_labels in words for label in word_labels]
        repeats = sum(left == right for left, right in zip(labels, labels[1:]))
        spans, _ = self._align_row_spans(
            labels, repeats, chunk["ctc"], chunk["length"]
        )
        if spans is None:
            return
        local_timed, _ = self._time_words(
            words,
            spans,
            chunk["boundary"][: chunk["length"]],
            chunk["length"],
        )
        stable_words = 0
        for index in range(first_leaked, len(timed)):
            local_start = offset + local_timed[index][0]
            local_end = offset + local_timed[index][1]
            _, global_start, global_end = timed[index]
            drift = max(
                abs(local_start - global_start),
                abs(local_end - global_end),
            )
            if drift <= CHUNK_PREFIX_ALIGNMENT_TOLERANCE:
                stable_words += 1
                if stable_words >= CHUNK_PREFIX_STABLE_WORDS:
                    break
                continue
            stable_words = 0
            timed[index] = (words[index][0], local_start, local_end)

    def _resegment_chunk_silences(self, chunk, words, baseline):
        """Reassign words to the audio intervals around long pauses.

        ``silence_spans`` only keeps pauses of 2.5 s or more.  A 1-2.5 s pause
        can still separate word groups, and when words are anchored on the
        wrong side of it the preceding word's span swallows them.  Add the
        near-miss long pauses from ``edge_silence_spans`` and include the word
        before a moved cut in the realignment so its end is retimed too.
        """
        quiet_spans = list(chunk.get("silence_spans", ()))
        for span in chunk.get("edge_silence_spans", ()):
            if (
                span[1] - span[0] >= SILENCE_CUT_EDGE_MIN_DURATION
                and span not in quiet_spans
            ):
                quiet_spans.append(span)
        if not quiet_spans:
            return {}
        quiet_spans.sort()
        factor = self.subsampling_factor
        frame_duration = self.hop_duration * factor
        valid_frames = min(
            len(chunk["ctc"]), -(-chunk["length"] // factor)
        )
        duration = chunk["length"] * self.hop_duration
        gaps = []
        for start, end in quiet_spans:
            if (
                start < SILENCE_EDGE_MARGIN
                or duration - end < SILENCE_EDGE_MARGIN
            ):
                continue
            left = max(0, int(math.floor(start / frame_duration)))
            right = min(valid_frames, int(math.ceil(end / frame_duration)))
            if left >= 3 and right <= valid_frames - 3 and right - left >= 10:
                gaps.append((start, left, right))
        if not gaps:
            return {}

        intervals = []
        cursor = 0
        for _, left, right in gaps:
            intervals.append((cursor, left))
            cursor = right
        intervals.append((cursor, valid_frames))
        centers = [
            sum(start < chunk["offset"] + gap_start for _, start, _ in baseline)
            for gap_start, _, _ in gaps
        ]
        candidates = [{0}]
        candidates.extend(
            set(
                range(
                    max(1, center - SILENCE_CUT_SEARCH_WORDS),
                    min(len(words), center + SILENCE_CUT_SEARCH_WORDS) + 1,
                )
            )
            for center in centers
        )
        candidates.append({len(words)})

        log_probs = _log_softmax(chunk["ctc"][:valid_frames])
        word_labels = [labels for _, labels in words]
        flat_labels = [label for labels in word_labels for label in labels]
        label_offsets = np.cumsum([0] + [len(labels) for labels in word_labels]).tolist()
        score_cache, path_cache = {}, {}

        def score(segment, first_word, last_word):
            key = (segment, first_word, last_word)
            if key not in score_cache:
                start, end = intervals[segment]
                labels = flat_labels[
                    label_offsets[first_word] : label_offsets[last_word]
                ]
                if not labels or end <= start:
                    score_cache[key] = -1e100
                else:
                    classes = np.unique(
                        np.asarray(labels + [self.blank], dtype=np.int64)
                    )
                    inverse = {int(label): index for index, label in enumerate(classes)}
                    targets = np.asarray(
                        [inverse[label] for label in labels], dtype=np.int64
                    )
                    try:
                        frame_labels, frame_scores = ctc_forced_align(
                            log_probs[start:end][:, classes],
                            targets,
                            inverse[self.blank],
                            require_complete=True,
                        )
                    except ValueError:
                        score_cache[key] = -1e100
                    else:
                        score_cache[key] = float(frame_scores.sum())
                        path_cache[key] = (
                            frame_labels,
                            classes,
                            start,
                            end,
                        )
            return score_cache[key]

        states = {0: (0.0, [])}
        for segment in range(len(intervals)):
            next_states = {}
            for last_word in candidates[segment + 1]:
                for first_word, (previous_score, previous_cuts) in states.items():
                    if first_word >= last_word:
                        continue
                    segment_score = score(segment, first_word, last_word)
                    candidate_score = previous_score + segment_score
                    if segment_score > -1e90 and (
                        last_word not in next_states
                        or candidate_score > next_states[last_word][0]
                    ):
                        next_states[last_word] = (
                            candidate_score,
                            previous_cuts + [last_word],
                        )
            states = next_states
        if len(words) not in states:
            return {}

        best_score, best_cuts = states[len(words)]
        baseline_score, first_word = 0.0, 0
        for segment, last_word in enumerate(centers + [len(words)]):
            baseline_score += score(segment, first_word, last_word)
            first_word = last_word
        if best_score - baseline_score < SILENCE_CUT_SCORE_MARGIN:
            return {}

        selected_cuts = best_cuts[:-1]
        changed_indices = set()
        for baseline_cut, selected_cut in zip(centers, selected_cuts):
            if baseline_cut == selected_cut:
                continue
            changed_indices.update(
                range(
                    max(0, min(baseline_cut, selected_cut) - 1),
                    min(
                        len(words),
                        max(baseline_cut, selected_cut)
                        + SILENCE_REALIGN_CONTEXT_WORDS,
                    ),
                )
            )
        if not changed_indices:
            return {}

        updates = {}
        bounds = [0] + selected_cuts + [len(words)]
        for segment, (first_word, last_word) in enumerate(
            zip(bounds[:-1], bounds[1:])
        ):
            frame_labels, classes, start, end = path_cache[
                (segment, first_word, last_word)
            ]
            token_spans = merge_tokens(
                classes[frame_labels], np.zeros(len(frame_labels)), self.blank
            )
            expected_labels = label_offsets[last_word] - label_offsets[first_word]
            if len(token_spans) != expected_labels:
                return {}
            boundary_start = start * factor
            boundary_end = min(chunk["length"], end * factor)
            word_spans, token_offset = [], 0
            for _, labels in words[first_word:last_word]:
                spans = token_spans[
                    token_offset : token_offset + len(labels)
                ]
                token_offset += len(labels)
                word_spans.append(
                    (spans[0][0] * factor, spans[-1][1] * factor)
                )
            local_words = [(word, [0]) for word, _ in words[first_word:last_word]]
            local_times, _ = self._time_words(
                local_words,
                word_spans,
                chunk["boundary"][boundary_start:boundary_end],
                boundary_end - boundary_start,
            )
            for index, (start_time, end_time) in enumerate(
                local_times, first_word
            ):
                if index in changed_indices:
                    updates[index] = (
                        words[index][0],
                        chunk["offset"]
                        + boundary_start * self.hop_duration
                        + start_time,
                        chunk["offset"]
                        + boundary_start * self.hop_duration
                        + end_time,
                    )
        return updates

    def _refine_chunk_quiet_onsets(self, chunk, timed):
        """Pull a numeric token's onset back over a skipped spoken word.

        The transcript can collapse a multi-word number ("two hundred") into a
        single numeric token ("200").  CTC sometimes anchors that token on the
        second spoken word, leaving the first one unlabelled; the token then
        starts 0.5-0.7 s late.  When the short pause immediately after the
        previous word is followed by enough voiced material before the token's
        CTC start, move the start back to the first voiced frame after that
        pause.  Only numeric tokens are eligible, so ordinary words are left
        untouched.
        """
        frame_rms = chunk.get("frame_rms")
        if frame_rms is None or len(frame_rms) < 3 or len(timed) < 2:
            return
        spans = _quiet_notch_spans(frame_rms)
        if not spans:
            return
        db = 20.0 * np.log10(np.maximum(frame_rms, 1e-6))
        offset = chunk.get("offset", 0.0)
        for index in range(1, len(timed)):
            word, start, end = timed[index]
            if not _is_numeric_word(word):
                continue
            duration = end - start
            if duration < QUIET_NOTCH_MIN_WORD_DURATION:
                continue
            previous_end = timed[index - 1][2]
            if start - previous_end < QUIET_NOTCH_MIN_PULLBACK:
                continue
            best = None
            for notch_start, notch_end in spans:
                notch_start += offset
                notch_end += offset
                notch_duration = notch_end - notch_start
                if not (
                    QUIET_NOTCH_MIN_DURATION
                    <= notch_duration
                    <= QUIET_NOTCH_MAX_DURATION
                ):
                    continue
                if notch_end > start - 0.18:
                    continue
                if notch_start < previous_end - 0.03:
                    continue
                if notch_start > previous_end + QUIET_NOTCH_MAX_AFTER_PREVIOUS:
                    continue
                if notch_start > start - QUIET_NOTCH_MIN_PULLBACK:
                    continue
                low = max(
                    0, int(round((notch_end - offset) / QUIET_FRAME_SECONDS))
                )
                high = min(
                    len(db),
                    int(round((start - offset) / QUIET_FRAME_SECONDS)),
                )
                if high <= low:
                    continue
                voiced = db[low:high] > QUIET_NOTCH_VOICED_DB
                voiced_duration = int(voiced.sum()) * QUIET_FRAME_SECONDS
                if (
                    voiced.mean() < QUIET_NOTCH_MIN_VOICED_FRACTION
                    or voiced_duration < QUIET_NOTCH_MIN_VOICED_DURATION
                ):
                    continue
                voiced_indices = np.flatnonzero(voiced)
                if not len(voiced_indices):
                    continue
                onset = (
                    offset
                    + (low + int(voiced_indices[0])) * QUIET_FRAME_SECONDS
                )
                if best is None or notch_start < best[0]:
                    best = (notch_start, notch_end, onset)
            if best is None:
                continue
            new_start = max(previous_end, best[2])
            pullback = start - new_start
            if not (
                QUIET_NOTCH_MIN_PULLBACK
                <= pullback
                <= QUIET_NOTCH_MAX_PULLBACK
            ):
                continue
            if end - new_start > QUIET_NOTCH_MAX_DURATION_RATIO * duration:
                continue
            timed[index] = (word, new_start, end)

    def _refine_compressed_word_splits(self, chunk, timed):
        """Split a compressed content word swallowed by the next fragment.

        The word timestamp head occasionally squeezes a short content word
        ("jack") into a few frames and lets the next fragment ("o'") absorb its
        audio.  When the over-long fragment contains a short quiet notch, that
        notch is the real word boundary.  Function words are excluded because
        they are naturally short (e.g. "the", "are").
        """
        frame_rms = chunk.get("frame_rms")
        if frame_rms is None or len(frame_rms) < 3 or len(timed) < 2:
            return
        spans = _quiet_notch_spans(frame_rms)
        if not spans:
            return
        offset = chunk.get("offset", 0.0)
        for index in range(len(timed) - 1):
            word, start, end = timed[index]
            next_word, next_start, next_end = timed[index + 1]
            if _is_function_word(word) or _is_function_word(next_word):
                continue
            duration = end - start
            next_duration = next_end - next_start
            if duration >= COMPRESSED_WORD_MAX_DURATION:
                continue
            if next_duration <= COMPRESSED_WORD_NEXT_MIN_DURATION:
                continue
            if next_start - end >= COMPRESSED_WORD_MAX_GAP:
                continue
            if next_end - start <= COMPRESSED_WORD_MIN_COMBINED:
                continue
            best = None
            for notch_start, notch_end in spans:
                notch_start += offset
                notch_end += offset
                if notch_start <= next_start + COMPRESSED_WORD_NOTCH_EDGE_MARGIN:
                    continue
                if notch_end >= next_end - COMPRESSED_WORD_NOTCH_EDGE_MARGIN:
                    continue
                if notch_start - end < COMPRESSED_WORD_MIN_SWALLOWED:
                    continue
                if notch_end - next_start < COMPRESSED_WORD_MIN_NEW_DURATION:
                    continue
                if best is None or notch_start > best[0]:
                    best = (notch_start, notch_end)
            if best is None:
                continue
            new_boundary = best[1]
            if new_boundary - start < COMPRESSED_WORD_MIN_NEW_DURATION:
                continue
            if next_end - new_boundary < COMPRESSED_WORD_MIN_NEXT_DURATION:
                continue
            timed[index] = (word, start, new_boundary)
            timed[index + 1] = (next_word, new_boundary, next_end)

    def _refine_orphaned_repeat_words(self, chunk, timed):
        """Move a silent duplicate-word stub into the following speech run.

        When the transcript repeats a word and the repeated CTC label has only
        a short spurious occurrence before a long pause, the first copy can be
        timed in the silence while the next copy's span covers both spoken
        words (``Long, long ago`` is a real example).  Merge the stub into the
        following span, then use the boundary head to split it.
        """
        frame_rms = chunk.get("frame_rms")
        if frame_rms is None or len(frame_rms) < 3 or len(timed) < 2:
            return
        offset = chunk.get("offset", 0.0)
        hop = self.hop_duration
        boundary = chunk.get("boundary")
        voiced_level = 10.0 ** (QUIET_NOTCH_VOICED_DB / 20.0)
        for index in range(len(timed) - 1):
            word, start, end = timed[index]
            next_word, next_start, next_end = timed[index + 1]
            duration = end - start
            next_duration = next_end - next_start
            if duration > ORPHANED_REPEAT_MAX_DURATION:
                continue
            if next_duration < ORPHANED_REPEAT_MIN_NEXT_DURATION:
                continue
            if next_start - end < ORPHANED_REPEAT_MIN_GAP:
                continue
            surface = _normalize_ctc_text(word, keep_spaces=False)
            if not surface or surface != _normalize_ctc_text(
                next_word, keep_spaces=False
            ):
                continue
            gap_left = max(0, int(round((end - offset) / hop)))
            gap_right = min(len(frame_rms), int(round((next_start - offset) / hop)))
            if gap_right <= gap_left:
                continue
            if float(np.mean(frame_rms[gap_left:gap_right] <= voiced_level)) < 0.80:
                continue
            next_left = max(0, int(round((next_start - offset) / hop)))
            next_right = min(
                len(frame_rms),
                int(round((next_start + 0.1 - offset) / hop)),
            )
            if not np.any(frame_rms[next_left:next_right] > voiced_level):
                continue
            min_part = ORPHANED_REPEAT_MIN_PART_DURATION
            low_time = next_start + min_part
            high_time = next_end - min_part
            if low_time >= high_time:
                continue
            split = next_start + next_duration / 2.0
            if boundary is not None and len(boundary):
                scores = -np.logaddexp(
                    0.0, -np.asarray(boundary, dtype=np.float64)
                )
                low = max(
                    0, int(math.ceil((low_time - offset) / hop))
                )
                high = min(
                    len(scores) - 1,
                    int(math.floor((high_time - offset) / hop)),
                )
                if low <= high:
                    positions = np.arange(low, high + 1)
                    values = scores[positions, 0] + scores[positions, 1]
                    split = offset + int(positions[int(np.argmax(values))]) * hop
            timed[index] = (word, next_start, split)
            timed[index + 1] = (next_word, split, next_end)

    def _align_labels_across_chunks(self, labels, num_frames, chunks):
        """Align labels in chunk windows, accepting cuts only across two blanks."""
        if not len(labels):
            return []
        chunk_log_probs = []
        spans, first_chunk, first_label = [], 0, 0
        for cut in range(1, len(chunks) + 1):
            if first_label == len(labels):
                break
            window_end = min(cut + 2, len(chunks))
            window_chunks = range(first_chunk, window_end)
            reaches_end = window_end == len(chunks)
            if reaches_end:
                end_label = len(labels)
            else:
                end_label = first_label + sum(
                    num_frames[index] for index in window_chunks
                )
            chunk_log_probs.extend(
                _log_softmax(chunks[index]["ctc"][: num_frames[index]])
                for index in range(first_chunk + len(chunk_log_probs), window_end)
            )
            if any(chunk["ctc"].shape[-1] != self.blank + 1 for chunk in chunks):
                raise ValueError("Tokenizer and word timestamp vocabulary do not match")
            piece_labels = labels[first_label:end_label]
            piece_repeats = sum(
                left == right for left, right in zip(piece_labels, piece_labels[1:])
            )
            classes = np.unique(
                np.asarray(piece_labels + [self.blank], dtype=np.int64)
            )
            inverse = {int(label): index for index, label in enumerate(classes)}
            targets = np.asarray([inverse[label] for label in piece_labels])
            blank = inverse[self.blank]
            log_probs = np.concatenate(
                [chunk_probs[:, classes] for chunk_probs in chunk_log_probs], axis=0
            )
            if not reaches_end or len(log_probs) < len(piece_labels) + piece_repeats:
                free_frames = np.zeros(
                    (len(piece_labels) + piece_repeats, len(classes)),
                    dtype=log_probs.dtype,
                )
                log_probs = np.concatenate((log_probs, free_frames), axis=0)
            frame_labels, frame_scores = ctc_forced_align(
                log_probs, targets, blank, require_complete=True
            )
            frame_labels = classes[frame_labels]
            end = sum(num_frames[first_chunk:cut])
            if cut < len(chunks) and not (
                frame_labels[end - 1] == frame_labels[end] == self.blank
            ):
                continue
            offset = sum(num_frames[:first_chunk])
            kept = merge_tokens(frame_labels[:end], frame_scores[:end], self.blank)
            spans.extend((start + offset, stop + offset) for start, stop in kept)
            chunk_log_probs = chunk_log_probs[cut - first_chunk :]
            first_chunk = cut
            first_label += len(kept)
        return spans

    def _spectrogram_spans(self, spans, lengths, num_frames):
        """Head-frame spans -> spectrogram frames of the whole audio, each frame
        from its own chunk's start; a label ending on a chunk's last head frame
        ends with the chunk."""
        chunk_starts = np.cumsum([0] + lengths)
        frame_starts = np.concatenate([
            start + self.subsampling_factor * np.arange(count)
            for start, count in zip(chunk_starts, num_frames)
        ]).tolist()
        chunk_ends = np.repeat(chunk_starts[1:], num_frames).tolist()
        return [
            (frame_starts[start], min(frame_starts[end - 1] + self.subsampling_factor,
                                      chunk_ends[end - 1]))
            for start, end in spans
        ]

    def _chunk_time(self, seconds, chunks, lengths):
        """Map concatenated feature time onto the original chunk sample offsets."""
        if not chunks:
            return seconds
        frame = seconds / self.hop_duration
        chunk_starts = np.cumsum([0] + lengths)
        index = min(
            np.searchsorted(chunk_starts[1:], frame, side="right"), len(chunks) - 1
        )
        local_frame = min(max(frame - chunk_starts[index], 0), lengths[index])
        return chunks[index]["offset"] + local_frame * self.hop_duration


def _log_softmax(logits: np.ndarray) -> np.ndarray:
    x = logits.astype(np.float64)
    return x - np.log(np.exp(x - x.max(axis=-1, keepdims=True)).sum(axis=-1, keepdims=True)) \
        - x.max(axis=-1, keepdims=True)
