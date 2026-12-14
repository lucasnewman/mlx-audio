"""Single-threaded Fish Realtime1-Mini turn handling and streaming synthesis."""

import logging
import re
from collections import deque
from pathlib import Path

import mlx.core as mx
import numpy as np

from mlx_audio.vad.models.fish_atd.decode import (
    BACKCHANNEL,
    EAGER,
    END,
    RESUMED,
    SPEAK,
    TAKEN,
)

ATD = "fishaudio/realtime1-mini-atd"
S2_PRO = "mlx-community/fish-audio-s2-pro"
DEFAULT_PROMPT = (
    "You are a helpful voice assistant. Answer naturally and concisely in the "
    "user's language. Use plain spoken language without markdown. "
    "Write every number in words in the user's language, even for answers "
    "that are just a number. For example, say 'Forty-two.' in English "
    "or '四十二。' in Chinese. Never use digits."
)
logger = logging.getLogger(__name__)


def load_components(model, vad_model, tts_model, *, thinker_bits=None):
    from mlx_audio import stt, tts, vad

    def load(component, loader, expected):
        if isinstance(component, (str, Path)):
            component = loader(component, strict=True)
            mx.clear_cache()
        if getattr(component, "model_type", None) != expected:
            raise ValueError(f"Expected a {expected} checkpoint")
        return component

    if thinker_bits is not None:
        from mlx import nn

        from mlx_audio.convert import build_quant_predicate

        if thinker_bits not in (4, 8) or not isinstance(model, (str, Path)):
            raise ValueError(
                "Use --thinker-bits 4 or 8 with a full-precision checkpoint"
            )
        model = stt.load(model, strict=True, lazy=True)
        if model.model_type != "fish_omni" or any(
            hasattr(layer, "scales") for layer in model.language_model.modules()
        ):
            raise ValueError("--thinker-bits requires a full-precision Thinker")
        nn.quantize(
            model,
            group_size=64,
            bits=thinker_bits,
            class_predicate=build_quant_predicate(model),
        )
        # Materialize one MoE layer at a time so the original and quantized
        # copies of the whole checkpoint never need to coexist in memory.
        for layer in model.language_model.model.layers:
            mx.eval(layer.parameters())
            mx.clear_cache()
        mx.eval(model.parameters())
        mx.clear_cache()

    return (
        load(model, stt.load, "fish_omni"),
        load(vad_model or ATD, vad.load, "fish_atd"),
        load(tts_model or S2_PRO, tts.load, "fish_speech"),
    )


def _phrase(text, final):
    """Return a speakable prefix, bounding latency on long sentences."""
    boundary = re.search(r"[。！？\n]|[.!?](?=\s|$)", text)
    if boundary:
        return text[: boundary.end()]
    if len(text) >= 120:
        space = text.rfind(" ", 0, 120)
        return text[: space if space > 0 else 120]
    return text if final else ""


class FishSession:
    """Drive ATD, Thinker and S2 Pro cooperatively on the MLX owner thread."""

    def __init__(
        self,
        thinker,
        atd,
        tts,
        output,
        *,
        system_prompt=None,
        ref_audio=None,
        ref_text=None,
        eager=True,
        seed=None,
        **options,
    ):
        self.atd = atd.create_streaming_session()
        self.input = thinker.create_streaming_session(
            system_prompt=DEFAULT_PROMPT if system_prompt is None else system_prompt,
            enable_thinking=False,
            **options,
        )
        self.tts = tts
        self.reference = (
            tts.prepare_reference_prompt(ref_audio, ref_text)
            if ref_audio is not None
            else None
        )
        self.output = output
        self.eager = eager
        self.seed = seed
        self.playing = False
        self.listening = False
        # Recover the onset when ATD pools evidence across packets.
        self.preroll = deque(maxlen=3)
        self.reply = None
        self.speech = None
        self.text = ""
        self.phrases = []

    def _synthesize(self, text):
        return self.tts.generate(
            text=text,
            stream=True,
            streaming_interval=0.1,
            verbose=False,
            reference_prompt=self.reference,
        )

    def warmup(self):
        # Materialize lazy weights and compile kernels before opening the mic.
        detector = self.atd.model.create_streaming_session()
        detector.step(np.zeros(detector.samples_needed, np.float32))
        session = self.input.model.create_streaming_session(enable_thinking=False)
        session.feed(np.zeros(16320, np.float32))
        reply = session.draft()
        reply.step(max_decode_tokens=2)
        reply.cancel()
        stream = self._synthesize("Hello.")
        try:
            mx.eval(next(stream).audio)
        finally:
            stream.close()
        # Exercise detection again after S2 has paged in its codec weights.
        detector.step(np.zeros(detector.samples_needed, np.float32))
        if self.seed is not None:
            mx.random.seed(self.seed)

    def _stop(self, interrupted=False):
        played = self.output.reset()
        if self.speech is not None:
            self.speech.close()
            self.speech = None
        self.reply.cancel()
        if self.playing:
            spoken = "".join(text for end, text in self.phrases if end <= played)
            self.input = self.reply.next_turn(spoken)
            logger.info(
                "Reply %s after %d samples: %r",
                "interrupted" if interrupted else "finished",
                played,
                spoken,
            )
            if spoken or interrupted:
                print(spoken.strip() + (" …" if interrupted else ""), flush=True)
        self.reply = None
        self.text = ""
        self.phrases.clear()
        self.playing = False

    def close(self):
        if self.speech is not None:
            self.speech.close()
        if self.reply is not None:
            self.reply.cancel()

    def feed(self, pcm):
        result = self.atd.step(pcm, playing=self.playing)
        event = result.decoded_token
        if event in (TAKEN, BACKCHANNEL, EAGER, END, RESUMED):
            logger.info("ATD %.3fs %s playing=%s", result.t_end_s, event, self.playing)
        self.preroll.append(pcm)
        if self.playing:
            if event != TAKEN:
                if event == BACKCHANNEL:
                    self.preroll.clear()
                return
            # Stop the speaker before doing any more inference.
            self._stop(interrupted=True)
        if event == RESUMED and self.reply is not None:
            self._stop()
        if not self.listening:
            # A backchannel ignored during playback can be followed by an
            # endpoint after playback drains. It has no user turn to close.
            if event not in (TAKEN, BACKCHANNEL, SPEAK, RESUMED):
                return
            self.listening = True
        for chunk in self.preroll:
            self.input.feed(chunk)
        self.preroll.clear()
        if event == END or (self.eager and event == EAGER):
            if self.reply is None:
                self.reply = self.input.draft()
            if event == END:
                self.playing = True
                self.listening = False
                self.output.commit()
        elif self.reply is None:
            # During confirmation keep the few trailing packets queued. Only
            # prefill those samples if the speaker actually resumes.
            self.input.step()

    def advance(self):
        """Do one bounded unit of work. Return False when waiting on audio."""
        if self.reply is None:
            return False
        if self.output.sealed:
            if self.playing and self.output.drained:
                self._stop()
            return False
        if self.speech is not None:
            if self.output.buffered:
                return False
            chunk = next(self.speech)
            self.output.enqueue(chunk.audio)
            if chunk.is_final_chunk:
                self.speech.close()
                self.speech = None
                self.phrases.append((self.output.written, self.current_phrase))
            return True
        phrase = _phrase(self.text, self.reply.done)
        if phrase:
            self.text = self.text[len(phrase) :]
            if phrase.strip():
                self.current_phrase = phrase
                self.speech = self._synthesize(phrase.strip())
        elif self.reply.done:
            self.output.seal()
        else:
            self.text += "".join(self.reply.step(max_decode_tokens=2))
        return True
