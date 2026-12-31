"""Fish live turn and audio tests without weights or audio hardware."""

from types import SimpleNamespace

import numpy as np
import pytest

from mlx_audio.sts import live
from mlx_audio.sts.fish_realtime import FishSession
from mlx_audio.vad.models.fish_atd.decode import (
    BACKCHANNEL,
    EAGER,
    END,
    RESUMED,
    SILENT,
    TAKEN,
)


def play(audio, size=10):
    pcm = np.empty((size, 1), np.float32)
    timing = SimpleNamespace(currentTime=1, outputBufferDacTime=1.01)
    audio.play(pcm, size, timing, SimpleNamespace(output_underflow=False))
    return pcm[:, 0]


def test_playout_waits_for_commit_and_dac(monkeypatch):
    clock = [0]
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    audio = live._FishAudio(100, 0.2)
    audio.enqueue(np.ones(5))
    audio.seal()
    assert not play(audio).any()
    audio.commit()
    np.testing.assert_array_equal(play(audio), [1] * 5 + [0] * 5)
    assert not audio.drained
    clock[0] = 0.07
    assert audio.drained and audio.reset() == 5
    assert not play(audio).any() and audio.underruns == 0


class Input:
    def __init__(self, model):
        self.model = model
        self.chunks = []

    def feed(self, pcm):
        self.chunks.append(pcm.item())

    def step(self):
        pass

    def draft(self):
        self.model.inputs.append(self.chunks.copy())
        return Reply(self.model)


class Reply:
    def __init__(self, model):
        self.model = model
        self.done = False

    def step(self, *, max_decode_tokens):
        self.done = True
        return ["First. Second."]

    def cancel(self):
        self.done = True

    def next_turn(self, spoken):
        self.model.history.append(spoken)
        return Input(self.model)


class Components:
    def __init__(self, events):
        self.events = iter(events)
        self.inputs = []
        self.history = []
        self.states = []
        self.closed = []

    def step(self, pcm, playing):
        self.states.append(playing)
        return SimpleNamespace(decoded_token=next(self.events), t_end_s=0)

    def create_streaming_session(self, **kwargs):
        return Input(self) if kwargs else self

    def generate(self, text, **kwargs):
        assert kwargs["stream"]
        try:
            yield SimpleNamespace(audio=np.ones(10), is_final_chunk=True)
        finally:
            self.closed.append(text)


def generate(session):
    for _ in range(20):
        if not session.advance():
            return
    pytest.fail("Generation did not yield for playback")


def test_resumed_discards_draft_and_retains_input():
    models = Components([SILENT, TAKEN, EAGER, RESUMED, END])
    audio = live._FishAudio(100, 0.1)
    session = FishSession(models, models, models, audio)
    for n in range(3):
        session.feed(np.array([n]))
    generate(session)
    assert audio.written == 20 and not play(audio).any()
    session.feed(np.array([3]))
    assert audio.written == 0 and not models.history
    session.feed(np.array([4]))
    assert models.inputs == [[0, 1, 2], [0, 1, 2, 3, 4]]
    assert not any(models.states)
    generate(session)
    assert play(audio).all()


def test_interruption_drops_unplayed_text_and_audio(monkeypatch):
    models = Components([TAKEN, EAGER, END, BACKCHANNEL, TAKEN, END])
    audio = live._FishAudio(100, 0)
    clock = [0]
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    session = FishSession(models, models, models, audio, eager=False)
    for n in range(2):
        session.feed(np.array([n]))
    assert not models.inputs
    session.feed(np.array([2]))
    generate(session)
    assert play(audio).all()
    clock[0] = 0.2
    session.feed(np.array([3]))
    assert session.playing and audio.output.size == 10
    session.feed(np.array([4]))
    assert not session.playing and not play(audio).any()
    assert models.history == ["First."]
    session.feed(np.array([5]))
    assert models.inputs[-1] == [4, 5]
    assert models.states == [False, False, False, True, True, False]


def test_fish_cli_and_local_dispatch(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text('{"model_type":"fish_omni"}')
    calls = []

    def run(*args, **kwargs):
        calls.append((args, kwargs))
        return live.LiveStats(0, 0)

    monkeypatch.setattr(live, "_run_fish", run)
    live.main(
        [
            "--model",
            str(tmp_path),
            "--vad-model",
            "atd",
            "--tts-model",
            "s2",
            "--ref-audio",
            "a.wav",
            "--ref-text",
            "hey",
            "--no-eager",
            "--max-tokens",
            "20",
        ]
    )
    args, kwargs = calls[0]
    assert args == (str(tmp_path), "atd", "s2")
    assert kwargs["options"] == {"eager": False, "max_tokens": 20}
    assert kwargs["ref_audio"] == "a.wav" and kwargs["ref_text"] == "hey"
    live.run_live("fishaudio/realtime1-mini-thinker")
    assert len(calls) == 2
    with pytest.raises(ValueError, match="Fish"):
        live.run_live("other", tts_model="s2")


def test_active_synthesizer_closed_before_replacement():
    models = Components([TAKEN, END, TAKEN])
    audio = live._FishAudio(100, 0)

    def streaming(text, **kwargs):
        try:
            while True:
                yield SimpleNamespace(audio=np.ones(10), is_final_chunk=False)
        finally:
            models.closed.append(text)

    models.generate = streaming
    session = FishSession(models, models, models, audio)
    session.feed(np.array([1]))
    session.feed(np.array([2]))
    generate(session)
    assert play(audio).all() and audio.output.size
    session.feed(np.array([3]))
    assert models.closed == ["First."]
    assert models.history == [""]
    assert not play(audio).any()


def test_playback_rebuffers_after_starvation():
    audio = live._FishAudio(100, 0.2)
    audio.commit()
    audio.enqueue(np.ones(10))
    assert not play(audio).any()
    audio.enqueue(np.ones(10))
    assert play(audio, 20).all()
    assert not play(audio).any()
    audio.enqueue(np.ones(5))
    assert not play(audio).any()
    audio.seal()
    assert play(audio, 5).all() and audio.underruns == 1


def test_voice_reference_is_prepared_once():
    models = Components([TAKEN, END])
    audio = live._FishAudio(100, 0)
    calls = []
    prompt = object()

    def prepare(pcm, transcript):
        calls.append((pcm, transcript))
        return prompt

    original = models.generate

    def generate_with_reference(text, **kwargs):
        assert kwargs["reference_prompt"] is prompt
        return original(text, **kwargs)

    models.prepare_reference_prompt = prepare
    models.generate = generate_with_reference
    session = FishSession(
        models, models, models, audio, ref_audio="clip", ref_text="hello"
    )
    session.feed(np.array([1]))
    session.feed(np.array([2]))
    generate(session)
    assert calls == [("clip", "hello")]
    assert models.closed == ["First.", "Second."]


def test_ignored_backchannel_cannot_trigger_after_playout(monkeypatch):
    models = Components([TAKEN, END, BACKCHANNEL, EAGER, END])
    audio = live._FishAudio(100, 0)
    clock = [0]
    monkeypatch.setattr(live.time, "monotonic", lambda: clock[0])
    session = FishSession(models, models, models, audio)
    session.feed(np.array([0]))
    session.feed(np.array([1]))
    generate(session)
    session.feed(np.array([2]))
    assert play(audio, 20).all()
    clock[0] = 0.3
    session.advance()
    assert models.history == ["First. Second."]
    session.feed(np.array([3]))
    session.feed(np.array([4]))
    assert len(models.inputs) == 1 and session.reply is None
