"""ZONOS3-Small: speech, transcription, translation, chat and sound generation."""

from __future__ import annotations

import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from mlx_audio.stt.models.base import STTOutput

from ..base import GenerationResult
from ..zonos3.generation import output_audio
from . import prompt as layouts
from . import tags
from .config import (
    FRAME_RATE,
    N_CODEBOOKS,
    SAMPLE_RATE,
    TEXT_PAD,
    TOKENS,
    LMConfig,
    ModelConfig,
)
from .context import ContextCompressor, WaveEncoder
from .generation import AudioSpan, frame_budget, sample_text
from .lm import LMState, Zonos3SmallLM
from .text import SmallTokenizer, allowed_text_ids

MIN_REFERENCE_SECONDS = 1.0
MAX_REFERENCE_SECONDS = 240.0
MAX_TRANSCRIBE_SECONDS = 300.0
_REPETITION_WINDOW = 96


class Model(nn.Module):
    sample_rate = SAMPLE_RATE
    preserve_ref_audio_path = True

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        c = LMConfig.from_dict(config.lm)
        self.lm = Zonos3SmallLM(c, config.experts)
        self.compressor = ContextCompressor(c)
        self.wave_encoder = WaveEncoder(config.wave_encoder)
        self._tokenizer = None
        self._decoder = None

    @classmethod
    def post_load_hook(cls, model, model_path):
        model._tokenizer = SmallTokenizer(Path(model_path) / "tokenizer.json")
        return model

    def _load_decoder(self):
        if self._decoder is None:
            from ..zonos3.codec import CodecDecoder

            self._decoder = CodecDecoder.load(Path(self.config.model_path) / "codec")
        return self._decoder

    # ------------------------------------------------------------------ inputs
    def encode_audio(
        self, audio, max_seconds: float | None = None, *, truncate: bool = True
    ) -> mx.array:
        """Encode mono 44.1 kHz audio at 15 Hz, clipping or rejecting overlong input."""
        from mlx_audio.utils import load_audio, promote_bfloat16_audio

        if isinstance(audio, (str, Path)):
            duration = max_seconds
            if duration is not None and not truncate:
                # Read one extra sample to distinguish an exact fit from a longer file.
                duration += 1 / SAMPLE_RATE
            audio = load_audio(str(audio), sample_rate=SAMPLE_RATE, duration=duration)
        pcm = np.asarray(promote_bfloat16_audio(audio), np.float32)
        if pcm.ndim != 1 or len(pcm) == 0 or not np.isfinite(pcm).all():
            raise ValueError(f"audio must be finite mono samples at {SAMPLE_RATE} Hz")
        if max_seconds is not None and len(pcm) > max_seconds * SAMPLE_RATE:
            if not truncate:
                raise ValueError(
                    f"split audio into clips of at most {max_seconds:g} s "
                    "and pass earlier text as context"
                )
            pcm = pcm[: int(max_seconds * SAMPLE_RATE)]
        latents = self.wave_encoder(mx.array(pcm))
        mx.eval(latents)
        return latents

    def _prefill(self, parts: list) -> tuple[LMState, mx.array, int]:
        rows, clips = layouts.build_rows(parts)
        context = None
        if clips:
            index = [r + i for r, clip in clips for i in range(len(clip))]
            compressed = [self.compressor(clip.latents, clip.x) for _, clip in clips]
            context = mx.array(index), mx.concatenate(compressed)
        state = LMState()
        hidden = self.lm.hidden(rows, state, context)[-1]
        mx.eval(hidden, state.arrays())
        return state, hidden, rows.shape[0]

    def _tokens(self):
        if self._tokenizer is None:
            raise RuntimeError("load the model with mlx_audio.tts.utils.load")
        return self._tokenizer

    # ------------------------------------------------------------------ speech
    def generate(
        self,
        text: str,
        voice=None,
        speed: float = 1.0,
        lang_code: str = "en",
        ref_audio=None,
        ref_text=None,
        instruct: str | None = None,
        pauses: bool = False,
        max_tokens: int | None = None,
        temperature: float = 0.75,
        top_k: int = 80,
        top_p: float = 0.69,
        repetition_penalty: float = 2.4,
        seed: int | None = None,
        stream: bool = False,
        streaming_interval: float = 0.5,
        **kwargs,
    ):
        """Speak ``text``.

        ``ref_audio``: one clip, or a list whose k-th clip is the voice of
        ``[speaker:k]`` in the text; ``ref_text``: optional matching transcripts.
        ``instruct``: a free-text description of the voice or delivery.
        ``pauses``: long pauses only at ``[pause:x]`` tags (seconds); implied by a tag.
        ``max_tokens``: limit in 15 Hz frames. The language is inferred from the text.
        """
        if speed != 1.0:
            raise ValueError("ZONOS3-Small has no speed control; use instruct")
        tok = self._tokens()
        clean = layouts.drop_short_pauses(tags.normalize(text))
        clean = layouts.drop_enclosing_quote(clean)
        if not clean:
            raise ValueError("text must not be empty")
        voices = self._voices(ref_audio, ref_text)
        parts, turns = layouts.tts(
            tok,
            clean,
            voices,
            [instruct] if instruct else [],
            pauses,
            x=self.lm.c.refcomp_x_tts,
        )
        yield from self._speak(
            parts,
            turns,
            max_tokens,
            seed,
            stream,
            streaming_interval,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

    def generate_sound(
        self,
        description: str,
        max_seconds: float = 30.0,
        temperature: float = 0.75,
        top_k: int = 80,
        top_p: float = 0.69,
        repetition_penalty: float = 2.4,
        seed: int | None = None,
        stream: bool = False,
        streaming_interval: float = 0.5,
    ):
        """Audio matching a text description."""
        if not description.strip():
            raise ValueError("description must not be empty")
        yield from self._speak(
            layouts.generate(self._tokens(), description),
            [([], description)],
            math.ceil(max_seconds * FRAME_RATE),
            seed,
            stream,
            streaming_interval,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

    def _voices(self, ref_audio, ref_text) -> list[layouts.Voice]:
        if ref_audio is None:
            return []
        clips = list(ref_audio) if isinstance(ref_audio, (list, tuple)) else [ref_audio]
        texts = list(ref_text) if isinstance(ref_text, (list, tuple)) else [ref_text]
        if texts == [None]:
            texts = [None] * len(clips)
        if len(texts) != len(clips):
            raise ValueError("ref_audio and ref_text must have the same length")
        voices = []
        for clip, transcript in zip(clips, texts):
            latents = self.encode_audio(clip, MAX_REFERENCE_SECONDS)
            if len(latents) < MIN_REFERENCE_SECONDS * FRAME_RATE:
                raise ValueError(
                    f"reference audio must be at least {MIN_REFERENCE_SECONDS} s"
                )
            voices.append(layouts.Voice(latents, transcript))
        return voices

    def _speak(
        self, parts, turns, max_frames, seed, stream, streaming_interval, **sampling
    ):
        if streaming_interval <= 0 or not math.isfinite(streaming_interval):
            raise ValueError("streaming_interval must be finite and positive")
        start = time.perf_counter()
        state, hidden, prompt_rows = self._prefill(parts)
        prefill = time.perf_counter() - start
        decoder = self._load_decoder()
        codec = decoder.stream() if stream else None
        interval = max(1, round(streaming_interval * FRAME_RATE))
        frames: list[np.ndarray] = []
        history: list[list[int]] = []
        left, steps = max_frames, 0

        def result(audio, final):
            return self._result(
                audio, decoder, start, prefill, prompt_rows, steps, stream, final
            )

        for i, (ids, text) in enumerate(turns):
            if left is not None and left < 1:
                break
            if i:  # the last sampled row, the end of that turn, then this turn's text
                follow = [layouts.text_row(t) for t in [layouts.END, *ids]]
                rows = mx.array([history[-1] + [TEXT_PAD], *follow], mx.int32)
                hidden = self.lm.hidden(rows, state)[-1]
            budget = frame_budget(text) if len(turns) > 1 or left is None else left
            span = AudioSpan(budget if left is None else min(budget, left))
            while True:
                key = None if seed is None else mx.random.key(seed + steps)
                row = span.sample(
                    self.lm.audio_logits(hidden),
                    history[-_REPETITION_WINDOW:],
                    key,
                    **sampling,
                )
                steps += 1
                history.append(row)
                done = span.push(row)
                if len(done):
                    frames.append(done)
                if stream and sum(map(len, frames)) >= interval:
                    audio = codec.decode(np.concatenate(frames))
                    frames.clear()
                    if len(audio):
                        yield result(audio, False)
                        start = time.perf_counter()
                if span.complete:
                    break
                hidden = self.lm.hidden(mx.array([row + [TEXT_PAD]]), state)[-1]
                mx.async_eval(hidden, state.arrays())
            if left is not None:
                left -= span.end
        codes = np.concatenate(frames or [np.zeros((0, N_CODEBOOKS), np.int32)])
        if stream:
            audio = np.concatenate([codec.decode(codes), codec.flush()])
        else:
            audio = decoder.decode(mx.array(codes))
        yield result(audio, True)

    def _result(self, audio, decoder, start, prefill, prompt, steps, stream, final):
        audio = output_audio(audio, decoder.output_gain(None))
        mx.eval(audio)
        elapsed = time.perf_counter() - start
        duration = len(audio) / SAMPLE_RATE
        return GenerationResult(
            audio=audio,
            samples=len(audio),
            sample_rate=SAMPLE_RATE,
            segment_idx=0,
            token_count=steps,
            audio_duration=f"{duration:.2f}s",
            real_time_factor=elapsed / duration if duration else 0.0,
            prompt={
                "tokens": prompt,
                "time": prefill,
                "tokens-per-sec": prompt / max(prefill, 1e-9),
            },
            audio_samples={
                "samples": len(audio),
                "samples-per-sec": len(audio) / max(elapsed, 1e-9),
            },
            processing_time_seconds=elapsed,
            peak_memory_usage=mx.get_peak_memory() / 1e9,
            is_streaming_chunk=stream,
            is_final_chunk=final,
        )

    # -------------------------------------------------------------------- text
    def transcribe(
        self,
        audio,
        instructions: list[str] = (),
        context: str | None = None,
        speaker_labels: bool = False,
        pauses: bool = False,
        max_tokens: int | None = None,
        **sampling,
    ) -> STTOutput:
        """Transcribe up to 300 s of audio (a path or mono 44.1 kHz samples).

        ``context``: the text before this audio; ``speaker_labels`` / ``pauses`` add
        ``[speaker:k]`` / ``[pause:x]`` tags (one or the other).
        """
        tok = self._tokens()
        instructions = layouts.asr_instructions(
            tok, list(instructions), speaker_labels, context, pauses
        )
        latents = self.encode_audio(audio, MAX_TRANSCRIBE_SECONDS, truncate=False)
        seconds = len(latents) / FRAME_RATE
        parts = layouts.asr(tok, latents, instructions, pauses, x=self.lm.c.x_user)
        limit = max_tokens or int(64 + 12 * seconds)
        return self._answer(parts, "TRANSCRIPT", limit, **sampling)

    def translate(self, audio, language: str = "English", **kwargs) -> STTOutput:
        instruction = layouts.TRANSLATE_INSTRUCTION.format(language=language)
        return self.transcribe(audio, [instruction], **kwargs)

    def chat(
        self,
        turns,
        system: str | None = None,
        task: str = "chat",
        max_tokens: int = 1024,
        **sampling,
    ) -> STTOutput:
        """Text reply to a conversation.

        ``turns``: ``{"role": "user" | "assistant", "content": ...}`` where content is a
        string or a list of strings, ``{"text": ...}`` and ``{"audio": path or samples}``.
        """
        turns = [(t["role"], self._content(t["content"])) for t in turns]
        parts = layouts.chat(self._tokens(), turns, task, system, x=self.lm.c.x_user)
        return self._answer(parts, "PLAIN", max_tokens, **sampling)

    def _content(self, content) -> list:
        out = []
        for part in content if isinstance(content, (list, tuple)) else [content]:
            if isinstance(part, dict) and "audio" in part:
                out.append(self.encode_audio(part["audio"]))
            else:
                out.append(part["text"] if isinstance(part, dict) else part)
        return out

    def _answer(
        self, parts, kind, max_tokens, seed: int | None = None, **sampling
    ) -> STTOutput:
        start = time.perf_counter()
        state, hidden, prompt_rows = self._prefill(parts)
        prefill = time.perf_counter() - start
        allowed = mx.array(allowed_text_ids(kind))
        ids: list[int] = []
        steps = 0
        while steps < max_tokens:
            key = None if seed is None else mx.random.key(seed + steps)
            token = sample_text(self.lm.text_logits(hidden), allowed, key, **sampling)
            steps += 1
            if token == TOKENS["end"]:
                break
            ids.append(token)
            if steps < max_tokens:
                rows = mx.array([layouts.text_row(token)], mx.int32)
                hidden = self.lm.hidden(rows, state)[-1]
        total = time.perf_counter() - start
        return STTOutput(
            text=self._tokens().decode(ids).strip(),
            prompt_tokens=prompt_rows,
            generation_tokens=steps,
            total_tokens=prompt_rows + steps,
            prompt_tps=prompt_rows / max(prefill, 1e-9),
            generation_tps=steps / max(total - prefill, 1e-9),
            total_time=total,
        )
