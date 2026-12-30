"""Adapter for the shared 24 kHz microphone and playback loop."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_audio.resample import sinc_resample

SAMPLES = 9600  # Five 80 ms frames.


@dataclass
class LiveFrame:
    audio: mx.array
    text: str = ""
    done: bool = False

    def resolve(self):
        mx.eval(self.audio)
        return self


class LiveSession:
    def __init__(self, model, *, max_frames=None, **options):
        if max_frames is not None and max_frames <= 0:
            raise ValueError("max_frames must be positive")
        if not model.config.talker:
            raise ValueError("Use the paired checkpoint for live conversation")
        self.call = model.new_duplex_session(**options)
        self.limit = max_frames
        self.buffer = np.empty(0, np.float32)

    def start_async(self):
        # One input interval of silence while the first 400 ms are captured.
        return LiveFrame(mx.zeros(SAMPLES))

    def feed(self, samples):
        self.buffer = np.concatenate([self.buffer, samples])

    @property
    def frames_ready(self):
        return len(self.buffer) // SAMPLES

    def step_async(self):
        chunk = mx.array(self.buffer[:SAMPLES])
        self.buffer = self.buffer[SAMPLES:]
        event = self.call.step(sinc_resample(chunk, 24000, 16000))
        if event["protocol_errors"]:
            raise ValueError(event["protocol_errors"])
        pcm = event["audio"]
        pcm = mx.zeros(SAMPLES) if pcm is None else mx.pad(pcm, (0, SAMPLES - pcm.size))
        mx.async_eval(pcm)
        text = event["text"] + ("\n" if event["turn_eos"] else "")
        return LiveFrame(pcm, text, self.call.seq == self.limit)

    def synchronize_decoder(self):
        self.call.close()
