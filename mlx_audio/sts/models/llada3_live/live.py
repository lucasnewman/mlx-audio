"""Adapter for the shared 24 kHz microphone and playback loop."""

import sys
import time
from collections import deque
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from mlx_audio.resample import sinc_resample

SAMPLES = 9600  # Five 80 ms frames.


def _dbfs(amplitude):
    return f"{20 * np.log10(amplitude):.1f}dBFS" if amplitude else "-inf dBFS"


def _rms(samples):
    return _dbfs(np.sqrt(np.mean(np.square(np.asarray(samples)))))


class _SilenceGate:
    """Adapted from inclusionAI/LLaDA3.0-Live web/audio_input.py (Apache-2.0)."""

    # Raw microphones can be quieter than the browser's gain-controlled audio.
    MIN_DB = -40.0

    def __init__(self, threshold_db=None):
        if threshold_db is not None and not -72 <= threshold_db <= -6:
            raise ValueError("silence_threshold_db must be between -72 and -6 dBFS")
        self.automatic = threshold_db is None
        self.threshold_db = self.MIN_DB if self.automatic else threshold_db
        self.levels = deque(maxlen=100)  # Two seconds of 20 ms frames.
        self.keep_tail = False

    def _adapt(self, levels):
        # Digital mute says nothing about room noise. Only a stable background
        # can raise the threshold, so speech doesn't train the gate to mute it.
        audible = levels[levels > -119]
        self.levels.extend(audible)
        if not audible.size or len(self.levels) < 80:
            return
        low, floor, high = np.percentile(self.levels, [10, 20, 90])
        target = np.clip(floor + 6, self.MIN_DB, -28)
        if target <= self.threshold_db or high - low <= 4:
            # Rise by at most 6 dB/s and fall by at most 12 dB/s.
            self.threshold_db += float(np.clip(target - self.threshold_db, -4.8, 2.4))

    def should_gate(self, wave):
        samples = np.asarray(wave)
        if not np.isfinite(samples).all():
            raise ValueError("Nonfinite microphone input")
        power = np.mean(samples.reshape(-1, 320) ** 2, axis=1)
        levels = 10 * np.log10(np.maximum(power, 1e-12))
        if self.automatic:
            self._adapt(levels)
        threshold = 10 ** (self.threshold_db / 20)
        # Keep transients and short syllables (60 ms above threshold) even
        # when the average over the whole 400 ms chunk is low.
        above = levels >= self.threshold_db
        active = (
            power.mean() >= threshold**2
            or np.max(np.abs(samples)) >= 10 * threshold
            or (
                levels.min() < self.threshold_db - 6
                and np.any(above[:-2] & above[1:-1] & above[2:])
            )
        )
        # Keep one trailing chunk to avoid clipping a word across a boundary.
        gated = not active and not self.keep_tail
        self.keep_tail = active
        return gated


@dataclass
class LiveFrame:
    audio: mx.array
    text: str = ""
    done: bool = False

    def resolve(self):
        mx.eval(self.audio)
        return self


class LiveSession:
    def __init__(
        self,
        model,
        *,
        max_frames=None,
        debug=False,
        silence_gate=True,
        silence_threshold_db=None,
        **options,
    ):
        if max_frames is not None and max_frames <= 0:
            raise ValueError("max_frames must be positive")
        if not model.config.talker:
            raise ValueError("Use the paired checkpoint for live conversation")
        self.gate = _SilenceGate(silence_threshold_db) if silence_gate else None
        self.call = model.new_duplex_session(**options)
        self.debug = debug
        self.zero_chunks = 0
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
        mic = self.buffer[:SAMPLES]
        self.buffer = self.buffer[SAMPLES:]
        if self.debug:
            started = time.perf_counter()
        wave = sinc_resample(mx.array(mic), 24000, 16000)
        # The Thinker expects digital silence in pauses. Never skip a tick:
        # it still has to decide when to answer and advance the Talker.
        gated = self.gate is not None and self.gate.should_gate(wave)
        if gated:
            wave = mx.zeros_like(wave)
        event = self.call.step(wave)
        if self.debug:
            self._log_step(mic, wave, gated, event, time.perf_counter() - started)
        if event["protocol_errors"]:
            raise ValueError(event["protocol_errors"])
        pcm = event["audio"]
        pcm = mx.zeros(SAMPLES) if pcm is None else mx.pad(pcm, (0, SAMPLES - pcm.size))
        mx.async_eval(pcm)
        text = event["text"] + ("\n" if event["turn_eos"] else "")
        return LiveFrame(pcm, text, self.call.seq == self.limit)

    def _log_step(self, mic, wave, gated, event, elapsed):
        # Inspect unpadded audio on the inference thread, never in the callback.
        peak = np.max(np.abs(mic))
        self.zero_chunks = self.zero_chunks + 1 if peak == 0 else 0
        threshold = f"{self.gate.threshold_db:.1f}dBFS" if self.gate else "off"
        pcm = event["audio"]
        output = "none" if pcm is None else f"{pcm.size / 24:.0f}ms rms={_rms(pcm)}"
        print(
            f"[llada] chunk={event['seq']} mic_rms={_rms(mic)} peak={_dbfs(peak)} "
            f"16k_rms={_rms(wave)} gated={gated} threshold={threshold} "
            f"state={event['state']} "
            f"text_tokens={len(event['text_token_ids'])} turn_eos={event['turn_eos']} "
            f"cache={event['cache_tokens']} output={output} step={elapsed * 1000:.0f}ms",
            file=sys.stderr,
            flush=True,
        )
        for task in event["delegations"]:
            print(
                f"[llada] chunk={event['seq']} delegation={task['content']!r}",
                file=sys.stderr,
                flush=True,
            )
        if event.get("delegation_feedback"):
            print(
                f"[llada] chunk={event['seq']} delegation_feedback=True",
                file=sys.stderr,
                flush=True,
            )
        if self.zero_chunks == 5:
            print(
                "[mic] Two seconds of all-zero input. Check microphone permission, "
                "mute and --input-device (see --list-devices).",
                file=sys.stderr,
                flush=True,
            )

    def synchronize_decoder(self):
        self.call.close()
