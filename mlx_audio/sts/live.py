"""Run a full-duplex STS session with a microphone and speakers."""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Event

import numpy as np
import sounddevice as sd


class _AudioBuffer:
    """Fixed-capacity mono ring buffer; the caller owns synchronization."""

    def __init__(self, capacity):
        self.data = np.empty(capacity, dtype=np.float32)
        self.start = 0
        self.size = 0

    def write(self, samples):
        count = len(samples)
        if count > len(self.data) - self.size:
            raise BufferError("Audio buffer is full")
        end = (self.start + self.size) % len(self.data)
        first = min(count, len(self.data) - end)
        self.data[end : end + first] = samples[:first]
        self.data[: count - first] = samples[first:]
        self.size += count

    def read_into(self, destination):
        count = min(len(destination), self.size)
        first = min(count, len(self.data) - self.start)
        destination[:first] = self.data[self.start : self.start + first]
        destination[first:count] = self.data[: count - first]
        self.start = (self.start + count) % len(self.data)
        self.size -= count
        return count


class _LiveAudio:
    """Transfer PCM between the audio callback and the inference thread."""

    def __init__(self, capacity):
        self.input = _AudioBuffer(capacity)
        self.output = _AudioBuffer(capacity)
        self.condition = Condition()
        self.finished = Event()
        self.draining = False
        self.error = None
        self.underruns = 0

    def enqueue(self, audio):
        samples = np.asarray(audio, dtype=np.float32)
        if samples.ndim != 1:
            raise ValueError("Live session output must be mono [samples]")
        with self.condition:
            try:
                self.output.write(samples)
            except BufferError as error:
                raise RuntimeError("Speaker playback could not keep up") from error

    def _capture(self, indata, status):
        if status.input_overflow:
            self.error = "Microphone overflow: audio input was lost"
        else:
            try:
                self.input.write(indata[:, 0])
            except BufferError:
                self.error = (
                    "Inference could not keep up with the microphone. "
                    "Try an 8-bit model or close other GPU workloads."
                )
        if self.error is not None:
            self.condition.notify_all()
            raise sd.CallbackAbort

    def callback(self, indata, outdata, frames, callback_time, status):
        # Only copy PCM here; inference, printing, and device calls stay outside.
        outdata.fill(0)
        with self.condition:
            if not self.draining:
                self._capture(indata, status)
            count = self.output.read_into(outdata[:, 0])
            if status.output_underflow or (count < frames and not self.draining):
                self.underruns += 1
            self.condition.notify_all()
            if self.draining and self.output.size == 0:
                # CallbackStop plays the final filled buffer before stopping.
                raise sd.CallbackStop

    def receive(self, stream, *, timeout=0.1):
        with self.condition:
            if not self.input.size and self.error is None:
                if not stream.active:
                    raise RuntimeError("Audio stream stopped unexpectedly")
                self.condition.wait(timeout=timeout)
            if self.error is not None:
                raise RuntimeError(self.error)
            if not self.input.size:
                if not stream.active:
                    raise RuntimeError("Audio stream stopped unexpectedly")
                return None
            audio = np.empty(self.input.size, dtype=np.float32)
            self.input.read_into(audio)
            return audio

    def finish(self):
        with self.condition:
            self.draining = True


@dataclass
class LiveStats:
    frames: int
    underruns: int


def run_session(
    session,
    sample_rate,
    *,
    input_device=None,
    output_device=None,
    playback_buffer=0.1,
    debug=False,
):
    """Play and capture audio until ``frame.done`` or Ctrl-C.

    The caller loads the model on this same thread. A session exposes
    ``start_async()``, ``feed(samples)``, ``frames_ready``, ``step_async()``,
    and ``synchronize_decoder()``. Resolve pending frames to get mono PCM,
    incremental text, and a completion flag. Microphone input is bounded to
    one second so overload cannot accumulate an ever-growing delay.
    """
    if not 0 <= playback_buffer <= 0.5:
        raise ValueError("playback_buffer must be between 0 and 0.5 seconds")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if not all(
        callable(getattr(session, name, None))
        for name in ("start_async", "step_async", "synchronize_decoder")
    ):
        raise ValueError("This session does not support asynchronous decoding")
    bridge = _LiveAudio(int(sample_rate))
    sd.check_input_settings(
        device=input_device, channels=1, dtype="float32", samplerate=sample_rate
    )
    sd.check_output_settings(
        device=output_device, channels=1, dtype="float32", samplerate=sample_rate
    )
    stream = sd.Stream(
        samplerate=sample_rate,
        device=(input_device, output_device),
        channels=1,
        dtype="float32",
        blocksize=0,
        latency="low",
        callback=bridge.callback,
        finished_callback=bridge.finished.set,
    )
    frame_count = 0

    def emit(frame):
        nonlocal frame_count
        bridge.enqueue(frame.audio)
        frame_count += 1
        print(frame.text, end="", flush=True)

    try:
        if debug:
            mic, speaker = stream.device
            print(
                f"[audio] input={mic} {sd.query_devices(mic, 'input')['name']!r} "
                f"output={speaker} {sd.query_devices(speaker, 'output')['name']!r} "
                f"rate={stream.samplerate:g}Hz mono buffer={playback_buffer * 1000:.0f}ms",
                file=sys.stderr,
                flush=True,
            )
        print("Preparing the conversation…", file=sys.stderr, flush=True)
        warmup = getattr(session, "warmup", None)
        if callable(warmup):
            warmup()
        frame = session.start_async().resolve()
        bridge.enqueue(np.zeros(round(sample_rate * playback_buffer), dtype=np.float32))
        emit(frame)
        if frame.done:
            bridge.finish()
        print(
            "Listening. Press Ctrl-C to stop. Use headphones to avoid feedback.",
            file=sys.stderr,
            flush=True,
        )
        stream.start()
        if debug:
            last_input = time.monotonic()
        while not frame.done:
            audio = bridge.receive(stream)
            if audio is not None:
                session.feed(audio)
                if debug:
                    last_input = time.monotonic()
            elif debug and time.monotonic() - last_input >= 2:
                print(
                    "[mic] No samples received for 2 seconds. Check the input device.",
                    file=sys.stderr,
                    flush=True,
                )
                last_input = time.monotonic()
            pending = None
            while session.frames_ready and not frame.done:
                frame = session.step_async()
                # At most two PCM frames are in flight. If input has backed
                # up, generate the next latent before resolving the previous
                # audio, allowing its decode to overlap the next backbone.
                if pending is not None:
                    emit(pending.resolve())
                pending = frame
                if not frame.done:
                    # Encode already captured microphone chunks while the
                    # decoder runs; never wait for a future mic callback.
                    audio = bridge.receive(stream, timeout=0)
                    if audio is not None:
                        session.feed(audio)
            if pending is not None:
                frame = pending.resolve()
                emit(frame)
        bridge.finish()
        # Wait for the callback's final buffer to reach the output device.
        latency = max(stream.latency)
        if not bridge.finished.wait(timeout=3.0 + latency):
            raise RuntimeError("Timed out while draining speaker audio")
        if bridge.error is not None:
            raise RuntimeError(bridge.error)
        return LiveStats(frames=frame_count, underruns=bridge.underruns)
    finally:
        try:
            stream.abort()
        finally:
            stream.close()
            session.synchronize_decoder()
            print(flush=True)


class _FishAudio(_LiveAudio):
    """Independent 16 kHz capture and native-rate S2 playback callbacks."""

    def __init__(self, output_rate, playback_buffer):
        super().__init__(2 * 16000)
        self.output = _AudioBuffer(output_rate)
        self.rate = output_rate
        self.threshold = round(output_rate * playback_buffer)
        self.pending = deque()
        self.played = 0
        self.reset()

    def capture(self, indata, frames, callback_time, status):
        with self.condition:
            if not self.draining:
                self._capture(indata, status)
            self.condition.notify_all()

    def take(self, count):
        with self.condition:
            if self.error:
                raise RuntimeError(self.error)
            if self.input.size < count:
                return None
            pcm = np.empty(count, np.float32)
            self.input.read_into(pcm)
            return pcm

    def _update_played(self):
        now = time.monotonic()
        while self.pending and self.pending[0][0] <= now:
            self.played = self.pending.popleft()[1]

    def reset(self):
        with self.condition:
            self._update_played()
            played = self.played
            self.output.size = 0
            self.pending.clear()
            self.committed = self.started = self.sealed = False
            self.submitted = self.played = 0
            return played

    @property
    def written(self):
        with self.condition:
            return self.submitted + self.output.size

    @property
    def buffered(self):
        with self.condition:
            # After playout starts, keep synthesizing ahead of occasional
            # inference stalls. Leave space for the next S2 chunk.
            return self.output.size >= 3 * self.rate // 4

    @property
    def drained(self):
        with self.condition:
            self._update_played()
            return not self.output.size and not self.pending

    def commit(self):
        with self.condition:
            self.committed = True

    def seal(self):
        with self.condition:
            self.sealed = True

    def play(self, outdata, frames, callback_time, status):
        outdata.fill(0)
        with self.condition:
            if not self.committed:
                return
            if not self.started:
                if self.output.size < self.threshold and not self.sealed:
                    return
                self.started = bool(self.output.size)
            count = self.output.read_into(outdata[:, 0])
            if count:
                self.submitted += count
                # A callback hands audio to PortAudio ahead of the DAC. Keep
                # ATD in playing mode until the final sample has been heard.
                delay = max(
                    0, callback_time.outputBufferDacTime - callback_time.currentTime
                )
                self._update_played()
                self.pending.append(
                    (time.monotonic() + delay + count / self.rate, self.submitted)
                )
            if self.started and (
                status.output_underflow or (count < frames and not self.sealed)
            ):
                self.underruns += 1
                if count < frames:
                    # Rebuild a cushion after a stall instead of playing
                    # successive short fragments separated by silence.
                    self.started = False
            self.condition.notify_all()


def _run_fish(
    model,
    vad_model,
    tts_model,
    *,
    ref_audio,
    ref_text,
    system_prompt,
    input_device,
    output_device,
    playback_buffer,
    options,
):
    from mlx_audio.lm.generate import wired_limit
    from mlx_audio.sts.fish_realtime import FishSession, load_components
    from mlx_audio.utils import load_audio

    unsupported = options.keys() - {
        "temperature",
        "top_k",
        "top_p",
        "max_tokens",
        "thinker_bits",
        "seed",
        "max_frames",
        "eager",
    }
    if unsupported:
        raise ValueError(f"Unsupported Fish options: {', '.join(sorted(unsupported))}")
    limit = options.pop("max_frames", None)
    if limit is not None and limit < 1:
        raise ValueError("max_frames must be positive")
    if not 0 <= playback_buffer <= 0.5:
        raise ValueError("playback_buffer must be between 0 and 0.5 seconds")
    if ref_text is not None and ref_audio is None:
        raise ValueError("--ref-text needs --ref-audio")
    print("Loading Fish Thinker, ATD and S2 Pro…", file=sys.stderr, flush=True)
    thinker, atd, tts = load_components(
        model, vad_model, tts_model, thinker_bits=options.pop("thinker_bits", None)
    )
    if ref_audio is not None:
        reference = str(ref_audio) if isinstance(ref_audio, Path) else ref_audio
        ref_audio = load_audio(reference, sample_rate=tts.sample_rate)
    bridge = _FishAudio(tts.sample_rate, playback_buffer)
    session = FishSession(
        thinker,
        atd,
        tts,
        bridge,
        system_prompt=system_prompt,
        ref_audio=ref_audio,
        ref_text=ref_text,
        **options,
    )
    mic = {
        "device": input_device,
        "channels": 1,
        "dtype": "float32",
        "samplerate": 16000,
    }
    speaker = {
        "device": output_device,
        "channels": 1,
        "dtype": "float32",
        "samplerate": tts.sample_rate,
    }
    sd.check_input_settings(**mic)
    sd.check_output_settings(**speaker)
    with wired_limit(thinker):
        return _run_fish_streams(session, bridge, mic, speaker, limit)


def _run_fish_streams(session, bridge, mic, speaker, limit):
    frames = 0
    try:
        print("Preparing the conversation…", file=sys.stderr, flush=True)
        session.warmup()
        with (
            sd.OutputStream(**speaker, latency="low", callback=bridge.play) as out,
            sd.InputStream(**mic, latency="low", callback=bridge.capture) as inp,
        ):
            print(
                "Listening. Press Ctrl-C to stop. Use headphones to avoid feedback.",
                file=sys.stderr,
                flush=True,
            )
            while not bridge.draining or session.playing:
                if not bridge.draining:
                    pcm = bridge.take(session.atd.samples_needed)
                    if pcm is not None:
                        frames += 1
                        if frames == limit:
                            bridge.finish()
                        session.feed(pcm)
                        continue
                if not inp.active or not out.active:
                    raise RuntimeError("Audio stream stopped unexpectedly")
                if not session.advance():
                    with bridge.condition:
                        bridge.condition.wait(timeout=0.02)
        return LiveStats(frames=frames, underruns=bridge.underruns)
    finally:
        session.close()


def _is_fish(model):
    if isinstance(model, (str, Path)):
        path = Path(model)
        if (path / "config.json").is_file():
            from mlx_audio.utils import load_config

            return load_config(path).get("model_type") == "fish_omni"
        return "realtime1-mini-thinker" in str(model).lower()
    return getattr(model, "model_type", None) == "fish_omni"


def run_live(
    model="higurashi-ai/Haru-4B",
    *,
    ref_audio=None,
    ref_text=None,
    vad_model=None,
    tts_model=None,
    system_prompt=None,
    input_device=None,
    output_device=None,
    playback_buffer=None,
    debug=False,
    silence_gate=True,
    silence_threshold_db=None,
    on_delegation=None,
    session_kwargs=None,
):
    """Connect a live STS model to audio devices.

    For LLaDA, on_delegation receives a completed task as a string in a
    background thread. It can return a short result, None, or an awaitable
    resolving to either. Only the model's spoken response is played.
    """
    if on_delegation is not None:
        session_kwargs = {**(session_kwargs or {}), "on_delegation": on_delegation}
    llada_options = (
        debug
        or not silence_gate
        or silence_threshold_db is not None
        or "on_delegation" in (session_kwargs or {})
    )
    if _is_fish(model):
        if llada_options:
            raise ValueError(
                "Debug, silence gate and delegation options require LLaDA3.0-Live"
            )
        return _run_fish(
            model,
            vad_model,
            tts_model,
            ref_audio=ref_audio,
            ref_text=ref_text,
            system_prompt=system_prompt,
            input_device=input_device,
            output_device=output_device,
            playback_buffer=0.45 if playback_buffer is None else playback_buffer,
            options=dict(session_kwargs or {}),
        )
    if any(option is not None for option in (vad_model, tts_model, ref_text)) or (
        {"eager", "max_tokens", "thinker_bits"} & (session_kwargs or {}).keys()
    ):
        raise ValueError("Select a Fish Realtime1-Mini Thinker to use Fish options")
    from mlx_audio.sts.utils import load_model

    if isinstance(model, (str, Path)):
        print(f"Loading {model}…", file=sys.stderr, flush=True)
        model = load_model(model, strict=True)
    if getattr(model, "model_type", None) == "llada3_live":
        from mlx_audio.sts.models.llada3_live.live import LiveSession

        if ref_audio is not None:
            raise ValueError("LLaDA3.0-Live uses a built-in voice")
        session = LiveSession(
            model,
            system_prompt=system_prompt,
            debug=debug,
            silence_gate=silence_gate,
            silence_threshold_db=silence_threshold_db,
            **(session_kwargs or {}),
        )
        return run_session(
            session,
            model.sample_rate,
            input_device=input_device,
            output_device=output_device,
            playback_buffer=0.35 if playback_buffer is None else playback_buffer,
            debug=debug,
        )
    if llada_options:
        raise ValueError(
            "Debug, silence gate and delegation options require LLaDA3.0-Live"
        )
    if getattr(model, "model_type", None) != "haru":
        raise ValueError(
            "The live STS CLI supports Haru, LLaDA3.0-Live and Fish Realtime1-Mini Thinker"
        )

    from mlx_audio.sts.models.haru import DuplexConfig
    from mlx_audio.sts.models.haru.audio import load_audio, prepare_reference

    config = DuplexConfig(**(session_kwargs or {}))
    reference = None
    if ref_audio is not None:
        reference = prepare_reference(
            load_audio(ref_audio, target_rate=model.sample_rate),
            max_seconds=config.reference_seconds,
            sample_rate=model.sample_rate,
        )
        if not len(reference):
            raise ValueError("The reference clip contains no audible speech")
    session = model.create_session(
        system_prompt=system_prompt, reference=reference, config=config
    )
    return run_session(
        session,
        model.sample_rate,
        input_device=input_device,
        output_device=output_device,
        playback_buffer=0.1 if playback_buffer is None else playback_buffer,
    )


def _device(value):
    try:
        return int(value)
    except ValueError:
        return value


def _positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def _delegation_callback(value):
    module, _, name = value.partition(":")
    if not module or not name.isidentifier():
        raise argparse.ArgumentTypeError("expected MODULE:FUNCTION")
    try:
        callback = getattr(importlib.import_module(module), name)
    except (ImportError, AttributeError, ValueError, TypeError) as error:
        raise argparse.ArgumentTypeError(f"Cannot load {value}: {error}") from error
    if not callable(callback):
        raise argparse.ArgumentTypeError(f"{value} is not callable")
    return callback


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Talk to Haru, LLaDA3.0-Live or Fish Realtime1-Mini with S2 Pro"
    )
    parser.add_argument(
        "--model", default="higurashi-ai/Haru-4B", help="Model ID or local checkpoint"
    )
    parser.add_argument("--ref-audio", help="Reference voice clip")
    fish = parser.add_argument_group("Fish Realtime1-Mini")
    fish.add_argument(
        "--vad-model", help="ATD checkpoint (default: fishaudio/realtime1-mini-atd)"
    )
    fish.add_argument(
        "--tts-model",
        help="S2 Pro checkpoint (default: mlx-community/fish-audio-s2-pro)",
    )
    fish.add_argument("--ref-text", help="Transcript of the S2 Pro reference clip")
    fish.add_argument(
        "--thinker-bits",
        type=int,
        choices=(4, 8),
        default=argparse.SUPPRESS,
        help="Quantize full-precision Thinker weights in memory at startup",
    )
    fish.add_argument(
        "--max-tokens",
        type=_positive_int,
        default=argparse.SUPPRESS,
        help="Thinker token limit per reply",
    )
    fish.add_argument(
        "--no-eager",
        action="store_false",
        dest="eager",
        default=argparse.SUPPRESS,
        help="Wait for a confirmed end before generating",
    )
    prompt = parser.add_mutually_exclusive_group()
    prompt.add_argument(
        "--system-prompt",
        help='Override the model\'s default system prompt; pass "" for no prompt',
    )
    prompt.add_argument(
        "--system-prompt-file", type=Path, help="UTF-8 character card file"
    )
    parser.add_argument(
        "--list-devices", action="store_true", help="List audio devices and exit"
    )
    llada = parser.add_argument_group("LLaDA3.0-Live")
    llada.add_argument(
        "--debug",
        action="store_true",
        help="Log devices, levels, model decisions, delegation text and timing to stderr",
    )
    llada.add_argument(
        "--on-delegation",
        type=_delegation_callback,
        metavar="MODULE:FUNCTION",
        help="Run a trusted Python callback on completed LLaDA task requests",
    )
    gate = llada.add_mutually_exclusive_group()
    gate.add_argument(
        "--silence-threshold-db",
        type=float,
        help="Use a fixed microphone threshold in dBFS (-72 to -6, default: adaptive from -40)",
    )
    gate.add_argument(
        "--no-silence-gate",
        action="store_false",
        dest="silence_gate",
        help="Pass background noise through to the Thinker",
    )
    parser.add_argument("--input-device", type=_device, help="Microphone index or name")
    parser.add_argument("--output-device", type=_device, help="Speaker index or name")
    parser.add_argument(
        "--playback-buffer",
        type=float,
        help="Initial playback cushion in seconds (Haru: 0.1, LLaDA: 0.35, Fish: 0.45, maximum: 0.5)",
    )
    generation = parser.add_argument_group("Session options")
    generation.add_argument(
        "--speak-first", action="store_true", default=argparse.SUPPRESS
    )
    generation.add_argument(
        "--max-frames",
        type=int,
        default=argparse.SUPPRESS,
        help="Limit Haru output frames, LLaDA 400 ms chunks or Fish 320 ms input packets",
    )
    generation.add_argument(
        "--steps",
        dest="meanflow_steps",
        metavar="STEPS",
        type=_positive_int,
        default=argparse.SUPPRESS,
        help="MeanFlow Euler steps per audio frame (positive integer; checkpoint default: 1 for Haru-4B)",
    )
    for name, kind in (
        ("temperature", float),
        ("top-k", int),
        ("top-p", float),
        ("guidance-scale", float),
        ("eop-bias", float),
        ("seed", int),
    ):
        generation.add_argument(f"--{name}", type=kind, default=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv=None):
    options = vars(parse_args(argv))
    if options.pop("list_devices"):
        print(sd.query_devices())
        return
    prompt_file = options.pop("system_prompt_file")
    session_kwargs = {
        name: options.pop(name)
        for name in (
            "speak_first",
            "max_frames",
            "max_tokens",
            "thinker_bits",
            "eager",
            "temperature",
            "top_k",
            "top_p",
            "guidance_scale",
            "meanflow_steps",
            "eop_bias",
            "seed",
        )
        if name in options
    }
    try:
        if prompt_file is not None:
            options["system_prompt"] = prompt_file.expanduser().read_text(
                encoding="utf-8"
            )
        stats = run_live(**options, session_kwargs=session_kwargs)
        print(f"Session finished after {stats.frames} frames.", file=sys.stderr)
        if stats.underruns:
            print(
                f"Playback underruns: {stats.underruns}. Try a larger --playback-buffer.",
                file=sys.stderr,
            )
    except KeyboardInterrupt:
        print("\nSession stopped.", file=sys.stderr)
    except (ValueError, RuntimeError, OSError, sd.PortAudioError) as error:
        print(f"Live STS error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
