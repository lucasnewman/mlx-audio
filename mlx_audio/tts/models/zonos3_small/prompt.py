# Adapted from Zyphra's ZONOS3-Small inference engine (Apache-2.0):
# https://github.com/Zyphra/ZONOS3-Small
"""Prompt layouts (chat format v1).

A prompt is a list of parts: a list of text ids (one row each) or ``Audio``, a
clip's latents compressed to ``ceil(frames / x)`` rows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import mlx.core as mx

from .config import AUDIO_PAD, N_CODEBOOKS, TEXT_PAD, TOKENS, pause_bucket
from .text import SPECIAL_SURFACE

SPEAKER_LABEL_INSTRUCTION = "Label each speaker turn as [speaker:k]."
TRANSLATE_INSTRUCTION = "Translate the speech into {language}."
EARLIER_INSTRUCTION = "Earlier in this recording: “{}”"
INSTRUCTION_TOKENS = 256
SYSTEM_PROMPT_TOKENS = 4096

SYSTEM, USER, ASSISTANT, END, AUDIO = (
    TOKENS[k] for k in ("system", "user", "assistant", "end", "audio")
)
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af\uf900-\ufaff]")


@dataclass
class Audio:
    latents: mx.array  # [frames, latent_dim]
    x: int  # latent frames per prompt row

    def __len__(self) -> int:
        return -(-self.latents.shape[0] // self.x)


@dataclass
class Voice:
    latents: mx.array
    transcript: str | None = None


def build_rows(parts: list) -> tuple[mx.array, list[tuple[int, Audio]]]:
    """Token rows ``[n, 11]`` and the audio clips with their first row."""
    text, clips = [], []
    for part in parts:
        if isinstance(part, Audio):
            clips.append((len(text), part))
            text += [TEXT_PAD] * len(part)
        else:
            text += part
    rows = mx.full((len(text), N_CODEBOOKS + 1), AUDIO_PAD, mx.int32)
    rows[:, N_CODEBOOKS] = mx.array(text, mx.int32)
    return rows, clips


def text_row(token: int) -> list[int]:
    return [AUDIO_PAD] * N_CODEBOOKS + [token]


def drop_short_pauses(text: str) -> str:
    """Remove ``[pause:x]`` tags under 0.35 s, which training never wrote."""

    def keep(m):
        short = m["p"] is not None and pause_bucket(float(m["p"])) is None
        return "" if short else m[0]

    out = SPECIAL_SURFACE.sub(keep, text)
    return out if out == text else re.sub(r"[ \t]{2,}", " ", out).strip()


_QUOTES = dict(zip('“„«‹「『‘"', '”“»›」』’"'))


def drop_enclosing_quote(text: str) -> str:
    """Drop an opening quotation mark and its closing mark at the end.

    Upstream found that text opening with a quotation mark can end speech early.
    """
    text = text.strip()
    close = _QUOTES.get(text[:1])
    if close is None:
        return text
    if len(text) > 1 and text.endswith(close):
        return text[1:-1].strip()
    return text[1:].strip()


def _speaker_turns(text: str) -> list[tuple[int, str]] | None:
    tags = [m for m in SPECIAL_SURFACE.finditer(text) if m["k"] and not m["bc"]]
    if not tags or text[: tags[0].start()].strip():
        return None
    ends = [m.start() for m in tags[1:]] + [len(text)]
    turns = [(int(m["k"]), text[m.end() : e].strip()) for m, e in zip(tags, ends)]
    return turns if all(t for _, t in turns) else None


def _by_appearance(text: str, voices: list[Voice]) -> tuple[str, list[Voice]]:
    """Number speakers by first appearance, with the voices in that order.

    The model hands out the listed voices in the order speakers appear, whatever
    their tag numbers, so this keeps ``[speaker:k]`` on the k-th voice given.
    """
    order = [int(m["k"]) for m in SPECIAL_SURFACE.finditer(text) if m["k"]]
    order = list(dict.fromkeys(order))
    if len(voices) < 2 or any(not 1 <= k <= len(voices) for k in order):
        return text, voices
    order += [k for k in range(1, len(voices) + 1) if k not in order]
    new = {old: i for i, old in enumerate(order, 1)}

    def renumber(m):
        return f"[{m['bc'] or ''}speaker:{new[int(m['k'])]}]" if m["k"] else m[0]

    return SPECIAL_SURFACE.sub(renumber, text), [voices[k - 1] for k in order]


def tts(
    tok,
    text: str,
    voices: list[Voice] = (),
    instructions: list[str] = (),
    pauses: bool = False,
    x: int = 2,
) -> tuple[list, list[tuple[list[int], str]]]:
    """Prompt parts up to the first ``<audio>`` and the turns to speak.

    Each turn is ``(ids written before its audio, text)``; the first turn's ids are
    already in the parts. There is one turn unless pause mode meets speaker labels,
    where training used one exchange per speaker turn.
    """
    text, voices = _by_appearance(text, list(voices))
    marks = list(SPECIAL_SURFACE.finditer(text))
    pauses = pauses or any(m["p"] and pause_bucket(float(m["p"])) for m in marks)
    turns = None
    if pauses and any(m["k"] and not m["bc"] for m in marks):
        turns = _speaker_turns(text)
        if turns is None:
            raise ValueError(
                "with pauses, text with speaker labels must open with a label and "
                "give every turn some text"
            )
    parts: list = [[SYSTEM, TOKENS["tts"]] + ([TOKENS["pauses"]] if pauses else [])]
    for k, voice in enumerate(voices, 1):
        ids = [TOKENS[f"speaker:{k}"]]
        if voice.transcript:
            ids += tok.chat_text_ids(" " + voice.transcript)
        parts += [ids + [AUDIO], Audio(voice.latents, x)]
    for instruction in instructions:
        parts.append(tok.chat_text_ids(" " + instruction))
    if turns is None:
        exchanges = [([USER, *tok.chat_text_ids(text), ASSISTANT, AUDIO], text)]
    else:
        exchanges = [
            (
                [USER, TOKENS[f"speaker:{k}"], *tok.chat_text_ids(t), ASSISTANT, AUDIO],
                t,
            )
            for k, t in turns
        ]
    return parts + [exchanges[0][0]], exchanges


def generate(tok, description: str) -> list:
    """Audio from a text description."""
    ids = tok.chat_text_ids(" " + description.strip())
    return [[SYSTEM, TOKENS["generate"], *ids, ASSISTANT, AUDIO]]


def _recent_words(tok, text: str, limit: int) -> str:
    """The longest tail of ``text`` from a word start (any CJK character) in ``limit`` tokens."""
    text = " ".join(text.split())
    if limit < 1 or not text:
        return ""
    cuts = [
        i
        for i in range(max(0, len(text) - 32 * limit), len(text))
        if not text[i].isspace()
        and (
            i == 0
            or text[i - 1].isspace()
            or _CJK.match(text[i])
            or _CJK.match(text[i - 1])
        )
    ]
    a, b = 0, len(cuts)
    while a < b:
        mid = (a + b) // 2
        if len(tok.chat_text_ids(" " + text[cuts[mid] :])) <= limit:
            b = mid
        else:
            a = mid + 1
    return text[cuts[a] :] if a < len(cuts) else ""


def asr_instructions(
    tok,
    instructions: list[str] = (),
    speaker_labels: bool = False,
    context: str | None = None,
    pauses: bool = False,
) -> list[str]:
    if pauses and speaker_labels:
        raise ValueError("pauses and speaker_labels cannot be combined")
    out = [SPEAKER_LABEL_INSTRUCTION] if speaker_labels else []
    out += instructions
    used = sum(len(tok.chat_text_ids(" " + t)) for t in out)
    if used > INSTRUCTION_TOKENS:
        raise ValueError(f"instructions take {used} of {INSTRUCTION_TOKENS} tokens")
    if context:
        wrapper = len(tok.chat_text_ids(" " + EARLIER_INSTRUCTION.format("")))
        recent = _recent_words(tok, context, INSTRUCTION_TOKENS - used - wrapper - 2)
        if recent:
            out.append(EARLIER_INSTRUCTION.format(recent))
    return out


def asr(tok, latents, instructions: list[str] = (), pauses=False, x: int = 4) -> list:
    ids = [SYSTEM, TOKENS["asr"]] + ([TOKENS["pauses"]] if pauses else [])
    for instruction in instructions:
        ids += tok.chat_text_ids(" " + instruction)
    return [ids + [USER, AUDIO], Audio(latents, x), [ASSISTANT]]


def chat(tok, turns, task: str = "chat", system: str | None = None, x: int = 4) -> list:
    """``turns``: ``(role, content)``; user content mixes strings and latents."""
    if task not in ("chat", "caption"):
        raise ValueError(f"task must be 'chat' or 'caption', not {task!r}")
    if not turns or turns[-1][0] != "user":
        raise ValueError("the last turn must be a user turn")
    parts: list = [[SYSTEM, TOKENS[task]]]
    if system and system.strip():
        if task != "chat":
            raise ValueError("a system prompt needs task 'chat'")
        ids = tok.chat_text_ids(" " + system.strip())
        if len(ids) > SYSTEM_PROMPT_TOKENS:
            raise ValueError(f"the system prompt exceeds {SYSTEM_PROMPT_TOKENS} tokens")
        parts.append(ids)
    for role, content in turns:
        if role == "user":
            parts.append([USER])
            for part in content:
                if isinstance(part, str):
                    parts.append(tok.chat_text_ids(" " + part.strip()))
                else:
                    parts += [[AUDIO], Audio(part, x)]
        elif role == "assistant":
            text = "".join(content).strip()
            parts.append([ASSISTANT, *tok.chat_text_ids(text), END])
        else:
            raise ValueError(f"unknown role {role!r}")
    return parts + [[ASSISTANT]]
