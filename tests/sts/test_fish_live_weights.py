"""Opt-in real-time replay with local speech fixtures and the three checkpoints."""

import os
import subprocess
import time
from contextlib import contextmanager
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest

from mlx_audio import audio_io
from mlx_audio.sts import live


def _render(tmp_path, name, text, voice="Samantha", rate=16000):
    path = tmp_path / f"{name}.wav"
    subprocess.run(
        [
            "say",
            "-v",
            voice,
            "-o",
            str(path),
            "--file-format=WAVE",
            f"--data-format=LEI16@{rate}",
            text,
        ],
        check=True,
    )
    return path


@pytest.mark.requires_weights
@pytest.mark.skipif(
    os.getenv("FISH_LIVE_TEST") != "1",
    reason="Requires macOS say, Thinker, ATD and S2 Pro",
)
def test_fish_live_conversation(tmp_path, monkeypatch, capsys):
    """Replace only the sound devices. Keep the MLX loop on the main thread."""
    prompts = [
        "My secret word is pineapple. Please say okay.",
        "What was my secret word? Answer in one word.",
        "Tell me a long story about a brave little rabbit.",
        "Stop! What is seven plus five? Answer with just the number.",
        "What was my secret word? Answer in one word.",
    ]
    clips = [
        audio_io.read(_render(tmp_path, i, text), dtype="float32")[0]
        for i, text in enumerate(prompts)
    ]
    ref_text = "Good morning. It looks like a beautiful day for a walk in the park."
    reference = _render(tmp_path, "ref", ref_text, "Daniel", 44100)
    output = SimpleNamespace(active=True)
    stop = Event()
    recording = []
    intervals = []

    @contextmanager
    def speaker(*, callback, samplerate, **kwargs):
        assert samplerate == 44100
        output.callback = callback
        yield output

    def pump(capture):
        bridge = output.callback.__self__
        status = SimpleNamespace(input_overflow=False, output_underflow=False)
        timing = SimpleNamespace(currentTime=0, outputBufferDacTime=0.01)
        start = time.monotonic()
        source = np.zeros(50 * 16000, np.float32)
        next_input = 65
        index = 0
        first = None
        while not stop.is_set():
            tick = len(recording)
            offset = tick * 160
            if bridge.committed and first is None:
                first = tick
            elif not bridge.committed and first is not None:
                intervals.append((first, tick))
                first = None
                # Wait for the answer to the interruption before asking again.
                if len(intervals) in (1, 2, 4):
                    next_input = tick + 80
            if index == 3 and bridge.submitted > 44100 * 1.1:
                next_input = tick
            if tick == next_input:
                clip = clips[index]
                source[offset : offset + len(clip)] = clip
                index += 1
            pcm = np.empty((441, 1), np.float32)
            capture(source[offset : offset + 160, None], 160, timing, status)
            output.callback(pcm, 441, timing, status)
            recording.append(pcm[:, 0])
            stop.wait(max(0, start + (tick + 1) / 100 - time.monotonic()))

    @contextmanager
    def mic(*, callback, samplerate, **kwargs):
        assert samplerate == 16000
        state = SimpleNamespace(active=True)

        def run():
            try:
                pump(callback)
            finally:
                state.active = False

        thread = Thread(target=run)
        thread.start()
        try:
            yield state
        finally:
            stop.set()
            thread.join()

    monkeypatch.setattr(live.sd, "check_input_settings", lambda **kw: None)
    monkeypatch.setattr(live.sd, "check_output_settings", lambda **kw: None)
    monkeypatch.setattr(live.sd, "InputStream", mic)
    monkeypatch.setattr(live.sd, "OutputStream", speaker)
    stats = live.run_live(
        "fishaudio/realtime1-mini-thinker",
        tts_model=os.environ.get("FISH_TTS_PATH"),
        ref_audio=reference,
        ref_text=ref_text,
        session_kwargs={
            "thinker_bits": 8,
            "seed": 4,
            "max_tokens": 160,
            "max_frames": 116,
        },
    )
    replies = capsys.readouterr().out.lower().splitlines()
    assert len(intervals) == len(replies) == 5
    assert "pineapple" in replies[1] and "pineapple" in replies[4]
    assert replies[2].endswith("…")
    assert "12" in replies[3] or "twelve" in replies[3]
    pcm = np.stack(recording)
    assert np.isfinite(pcm).all()
    for start, end in intervals:
        assert np.max(np.abs(pcm[start:end])) > 0.01
    assert np.count_nonzero(pcm[intervals[2][1] : intervals[3][0]]) == 0
    assert stats.underruns == 0
