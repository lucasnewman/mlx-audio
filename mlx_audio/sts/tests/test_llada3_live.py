"""Offline coverage for LLaDA3.0-Live and an opt-in checkpoint round trip."""

import asyncio
import json
import os
from collections import deque
from dataclasses import asdict
from queue import SimpleQueue
from threading import Event, get_ident

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from tokenizers import Tokenizer, models, pre_tokenizers

from mlx_audio import convert
from mlx_audio.registry import classify_model, model_type_from_config
from mlx_audio.sts.models.llada3_live import (
    Model,
    ModelConfig,
    copy_supporting_files,
    load_runtime_weights,
    prepare_config,
)
from mlx_audio.sts.models.llada3_live.delegation import DelegationWorker
from mlx_audio.sts.models.llada3_live.live import LiveSession, _SilenceGate
from mlx_audio.sts.models.llada3_live.protocol import DuplexProtocol, select_instruct
from mlx_audio.sts.models.llada3_live.speculative import draft_block
from mlx_audio.sts.models.llada3_live.talker import SpeechStream
from mlx_audio.sts.models.llada3_live.thinker import chunk_mel
from mlx_audio.sts.utils import infer_model_type_from_config, load_model
from mlx_audio.stt.tests.test_ming_v3_asr import tiny_text_config


def tokenizer():
    tok = Tokenizer(
        models.WordLevel(
            {"unk": 0, "hello": 1, "lookup": 2, "Paris": 3}, unk_token="unk"
        )
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(
        [
            "<silence>",
            "<response>",
            "<backchannel>",
            "<listen>",
            "<|turn_eos|>",
            "<|im_end|>",
            "<|im_start|>",
            "<|audio_start|>",
            "<|audio_pad|>",
            "<|audio_end|>",
            "<delegation>",
            "</delegation>",
            "<|喜悦|>",
        ]
    )
    return tok


def thinker_config():
    text = asdict(tiny_text_config(max_position_embeddings=32768))
    text.update(
        mask_token_id=30, self_spec_config={"block_size": 4, "valid_vocab_size": 31}
    )
    return {
        "model_type": "llada3_live",
        "audio_token_id": 12,
        "duplex": {
            "system_prompt": "assistant",
            "audio_left_context_chunks": 8,
            "protocol": {
                "ids": {
                    "silence": 4,
                    "response": 5,
                    "backchannel": 6,
                    "listen": 7,
                    "turn_eos": 8,
                    "im_end": 9,
                },
                "chunk_ms": 400,
                "max_text_tokens": 5,
            },
        },
        "thinker_config": {
            "text_config": text,
            "audio_config": {
                "d_model": 16,
                "downsample_hidden_size": 4,
                "encoder_layers": 1,
                "encoder_attention_heads": 2,
                "encoder_ffn_dim": 32,
                "adapter_hidden_dim": 16,
                "adapter_output_dim": 16,
            },
        },
    }


def talker_config():
    return {
        "model_type": "llada3_live_talker",
        "default_speaker": "default",
        "speakers": {"default": {"id": 12}},
        "tts_bos_token_id": 14,
        "tts_eos_token_id": 15,
        "tts_pad_token_id": 16,
        "default_temperature": 0.7,
        "default_top_p": 0.9,
        "default_top_k": 5,
        "default_seed": 43,
        "default_repetition_penalty": 1.05,
        "default_mtp_top_k": 5,
        "default_pad_after": 4,
        "default_sliding_seen": 8,
        "max_past": 128,
        "feedback_codebooks": 3,
        "default_silence_rms_threshold": 0.003,
        "default_silence_early_stop_frames": 38,
        "talker_config": {
            "hidden_size": 16,
            "text_hidden_size": 16,
            "intermediate_size": 32,
            "head_dim": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "num_hidden_layers": 1,
            "rms_norm_eps": 1e-6,
            "max_position_embeddings": 128,
            "rope_theta": 10000,
            "vocab_size": 32,
            "text_vocab_size": 32,
            "codec_think_id": 10,
            "codec_think_bos_id": 11,
            "codec_think_eos_id": 13,
            "codec_pad_id": 14,
            "codec_bos_id": 15,
            "codec_eos_token_id": 16,
            "codec_language_id": {"english": 17, "chinese": 18},
        },
        "mtp_config": {
            "dim": 16,
            "backbone_dim": 16,
            "vocab_size": 8,
            "num_codebooks": 3,
            "intermediate_size": 32,
            "num_heads": 2,
            "num_kv_heads": 1,
            "head_dim": 8,
            "norm_eps": 1e-6,
            "shared_layers": 1,
            "rope_theta": 10000,
            "residual_stream": True,
            "attention_gate": True,
        },
        "decoder_config": {
            "latent_dim": 16,
            "codebook_dim": 16,
            "codebook_size": 8,
            "decoder_dim": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "head_dim": 8,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "num_hidden_layers": 1,
            "num_quantizers": 3,
        },
    }


def tiny_model():
    model = Model(ModelConfig(thinker_config(), talker_config()))
    model.tokenizer = model.talker_tokenizer = tokenizer()
    model._router = [[0], [1, 2], [2], [3]]
    return model


def test_paired_loader_and_conversion(tmp_path):
    source = tmp_path / "source"
    config = {"model_name": "LLaDA3.0-Live"}
    assert model_type_from_config(config) == "llada3_live"
    assert classify_model("", "inclusionAI/LLaDA3.0-Live") == "sts"
    assert infer_model_type_from_config(talker_config()) == "llada3_live"
    assert convert.detect_model_domain(config, source) == convert.Domain.STS
    model = tiny_model()
    weights = dict(tree_flatten(model.parameters()))
    for name, cfg in [("thinker", thinker_config()), ("talker", talker_config())]:
        path = source / name
        path.mkdir(parents=True)
        (path / "config.json").write_text(json.dumps(cfg))
        tokenizer().save(str(path / "tokenizer.json"))
        subset = {
            k: v
            for k, v in weights.items()
            if k.startswith("thinker.") == (name == "thinker")
        }
        mx.save_safetensors(str(path / "model.safetensors"), subset)
    (source / "config.json").write_text(json.dumps(config))
    (source / "router").mkdir()
    (source / "router/mapping.json").write_text(
        json.dumps({"qwen_ids_by_live_id": model._router})
    )
    assert set(load_runtime_weights(source)) == set(weights)
    paired = load_model(source, strict=True)
    assert paired._router[1] == [1, 2]
    assert paired.thinker.audio_encoder.conv1.weight.shape == (4, 3, 3, 1)
    assert load_model(source / "talker", strict=True).config.thinker is None
    assert load_model(source / "thinker", strict=True).config.talker is None
    converted = tmp_path / "converted"
    copy_supporting_files(source, converted)
    assert not list(converted.rglob("*.safetensors"))
    (converted / "config.json").write_text(json.dumps(prepare_config(config, source)))
    mx.save_safetensors(str(converted / "model.safetensors"), weights)
    restored = load_model(converted, strict=True)
    assert restored.generate(text="hello", max_talker_steps=1).audio.shape == (1920,)


def test_sanitize_layout_and_codebooks():
    model = tiny_model()
    key = "thinker.language_model.model.layers.0.attention.k_conv1d_right.weight"
    base = "speech_decoder.quantizer.rvq_first.vq.layers.0"
    weights = model.sanitize(
        {
            "thinker.audio_encoder.conv1.weight": mx.zeros((4, 1, 3, 3)),
            key: mx.zeros((16, 1, 3)),
            "talker.model.codec_embedding.weight": mx.zeros((32, 16)),
            base + "._codebook.cluster_usage": mx.array([1, 2]),
            base + "._codebook.embedding_sum": mx.ones((2, 8)),
        }
    )
    assert weights[key].shape == (16, 3, 1)
    assert weights["thinker.audio_encoder.conv1.weight"].shape == (4, 3, 3, 1)
    assert weights["talker.model.embed_tokens.weight"].shape == (32, 16)
    assert weights[base + ".codebook.embed.weight"][1, 0].item() == 0.5
    assert model.sanitize(weights)["thinker.audio_encoder.conv1.weight"].shape == (
        4,
        3,
        3,
        1,
    )


def test_protocol_feedback_delegation_and_interruption():
    p = DuplexProtocol(tokenizer(), thinker_config())
    ids, start = p.chunk_ids(True)
    assert ids[start : start + 5] == [p.pad] * 5
    assert len(p.chunk_ids(False, prefix="Paris")[0]) > len(ids)
    with pytest.raises(ValueError, match="boundaries"):
        p.chunk_ids(False, prefix="<|im_end|>")
    a = p.parse([5, 16, 1, 14, 2, 9])
    assert (a["attributes"], a["text_token_ids"], a["delegations"]) == (
        ["喜悦"],
        [1],
        [],
    )
    b = p.parse([5, 3, 15, 8, 9])
    assert b["text"] == "" and b["delegations"] == [{"content": "lookup Paris"}]
    p.parse([5, 14, 2, 9])
    p.parse([7, 9])
    assert p.parse([5, 1, 8, 9])["text"] == "hello"
    assert not p.parse([5, 15, 1, 9])["text"]
    assert p.parse([4, 1, 9])["protocol_errors"]
    assert select_instruct(["喜悦", "语速慢", "四川话"]) == "西南官话"


@pytest.mark.parametrize("debug", [False, True])
def test_live_logs_only_complete_delegations(monkeypatch, capsys, debug):
    model = tiny_model()
    replies = iter([[5, 14, 2, 9], [5, 3, 15, 8, 9]])
    monkeypatch.setattr(type(model.thinker), "decode", lambda *args: next(replies))
    live = LiveSession(model, debug=debug)
    live.feed(np.zeros(2 * 9600, np.float32))
    assert live.step_async().resolve().text == ""
    assert "lookup" not in capsys.readouterr().err
    frame = live.step_async().resolve()
    assert not frame.text.strip() and not np.any(np.asarray(frame.audio))
    assert live.call.delegations is None
    logs = capsys.readouterr()
    assert not logs.out
    assert logs.err.count("delegation='lookup Paris'") == int(debug)
    live.synchronize_decoder()


def test_interrupted_and_malformed_requests_never_dispatch(monkeypatch):
    model = tiny_model()
    # An interrupted request, then a closed tag with an invalid turn ending.
    replies = iter([[5, 14, 2, 9], [7, 9], [5, 14, 2, 15, 8, 1, 9]])
    monkeypatch.setattr(type(model.thinker), "decode", lambda *args: next(replies))
    with model.new_duplex_session(on_delegation=lambda request: None) as call:
        worker = call.delegations
        for _ in range(2):
            assert not call.step(mx.zeros(6400))["delegations"]
        assert call.step(mx.zeros(6400))["protocol_errors"]
        assert worker.thread is None


def test_async_delegation_keeps_stepping_and_injects_once(monkeypatch, capsys):
    model = tiny_model()
    replies = iter([[5, 14, 2, 9], [5, 3, 15, 8, 9], [7, 9], [7, 9], [7, 9]])
    monkeypatch.setattr(type(model.thinker), "decode", lambda *args: next(replies))
    entered, release, published = Event(), Event(), Event()
    requests, prefixes = [], []

    class Results(SimpleQueue):
        def put(self, result):
            super().put(result)
            published.set()

    async def handle(content):
        await asyncio.sleep(0)
        requests.append((content, get_ident()))
        entered.set()
        if not release.wait(5):
            raise TimeoutError
        return "Paris <|im_end|>"

    live = LiveSession(model, on_delegation=handle, debug=True)
    live.call.delegations.results = Results()
    chunk_ids = live.call.protocol.chunk_ids

    def capture(first, prefix):
        prefixes.append(prefix)
        return chunk_ids(first, prefix)

    monkeypatch.setattr(live.call.protocol, "chunk_ids", capture)
    live.feed(np.zeros(5 * 9600, np.float32))
    try:
        live.step_async()
        assert live.call.delegations.thread is None
        live.step_async()
        assert entered.wait(2)
        live.step_async()
        assert prefixes == ["", "", ""]
        assert len(requests) == 1 and requests[0][0] == "lookup Paris"
        assert requests[0][1] != get_ident()
        release.set()
        assert published.wait(2)
        live.step_async()
        live.step_async()
        task = json.loads(prefixes[3])
        assert task["type"] == "task_event" and task["status"] == "completed"
        assert task["result"] == "Paris <|im_end|>"
        assert "<|im_end|>" not in prefixes[3] and prefixes[4] == ""
        logs = capsys.readouterr().err
        assert logs.count("delegation_feedback=True") == 1
        assert "<|im_end|>" not in logs
    finally:
        release.set()
        live.synchronize_decoder()


def test_manual_feedback_takes_precedence_and_sessions_are_isolated(monkeypatch):
    model = tiny_model()
    monkeypatch.setattr(type(model.thinker), "decode", lambda *args: [7, 9])
    options = {"on_delegation": lambda request: None}
    with (
        model.new_duplex_session(**options) as first,
        model.new_duplex_session(**options) as second,
    ):
        first.delegations.results.put({"type": "task_event", "result": "Paris"})
        wave = mx.zeros(6400)
        assert not first.step(wave, prefix="hello").get("delegation_feedback")
        assert not second.step(wave).get("delegation_feedback")
        assert first.step(wave)["delegation_feedback"]


def test_delegation_failure_and_recovery(capsys):
    def handle(content):
        if content == "error":
            raise RuntimeError("private details")
        if content == "skip":
            return None
        return "ready"

    worker = DelegationWorker(handle)
    try:
        for request in ("skip", "error", "retry"):
            worker.submit(request)
        failed = worker.results.get(timeout=2)
        assert failed["status"] == "failed"
        assert "private details" not in str(failed)
        result = worker.results.get(timeout=2)
        assert result["status"] == "completed" and result["result"] == "ready"
        assert worker.poll() == ""
        logs = capsys.readouterr().err
        assert "RuntimeError" in logs and "private details" not in logs
    finally:
        worker.close()


def test_close_discards_pending_delegations():
    entered, release = Event(), Event()
    calls = []

    def handle(content):
        calls.append(content)
        entered.set()
        release.wait(5)
        return "too late"

    with tiny_model().new_duplex_session(on_delegation=handle) as session:
        worker = session.delegations
        worker.submit("first")
        worker.submit("second")
        assert entered.wait(2)
    release.set()
    worker.thread.join(timeout=2)
    assert not worker.thread.is_alive()
    assert calls == ["first"] and worker.poll() == ""


def test_chunk_mel_keeps_quiet_frames_before_padding():
    mel = chunk_mel(mx.zeros(6400))
    assert mel.shape == (40, 128)
    np.testing.assert_allclose(np.asarray(mel), -1.5, atol=1e-6)


def test_rolling_audio_and_independent_sessions(monkeypatch):
    model = tiny_model()
    history = deque(maxlen=8)
    for i in range(10):
        y = model.thinker.encode(mx.zeros(6400), history)
        assert y.shape == (1, 5, 16)
    assert len(history) == 8 and mx.isfinite(y).all().item()
    replies = iter([[5, 1, 1, 1, 14, 2, 9], [5, 3, 15, 8, 9], [7, 9]])
    monkeypatch.setattr(type(model.thinker), "decode", lambda *args: next(replies))
    with model.new_duplex_session() as a, model.new_duplex_session() as b:
        with pytest.raises(ValueError, match="6400"):
            a.step(mx.zeros(6401))
        first = a.step(mx.zeros(6400))
        assert first["audio"].shape == (9600,)
        assert a.speech.text_tokens == 6
        assert b.seq == 0 and not b.history and b.speech is None
        assert a.step(mx.zeros(6400))["delegations"] == [{"content": "lookup Paris"}]
        assert a.step(mx.zeros(6400))["audio"] is None
        assert a.speech is None
    with pytest.raises(RuntimeError, match="closed"):
        a.step(mx.zeros(6400))


def test_talker_budget_applies_to_the_whole_reply(monkeypatch):
    model = tiny_model()
    replies = iter([[5, 1, 9], [5, 3, 8, 9]])
    monkeypatch.setattr(type(model.thinker), "decode", lambda *args: next(replies))
    result = model.generate(mx.zeros(6400), max_talker_steps=1)
    assert result.text == "hello Paris"
    assert result.audio.shape == (1920,)


def test_complete_english_numbers_and_partial_digits():
    model = tiny_model()
    model.talker_tokenizer.add_tokens(["12", "twelve"])
    spoken = SpeechStream(model, "english")
    spoken.push([17], final=True)
    assert spoken.pending[0] == 18
    fragment = SpeechStream(model, "english")
    fragment.push([17])
    assert fragment.pending[0] == 17


def test_self_spec_cache_matches_causal_decode():
    with mx.stream(mx.cpu):
        mx.random.seed(42)
        thinker = tiny_model().thinker
        lm = thinker.language_model
        cache = lm.make_cache()
        baseline = lm.make_cache()
        for prompt in ([2, 3, 4], [6, 7]):
            embeds = thinker.embed(prompt)
            ar = thinker.decode(embeds, baseline, -1, 7, "ar")
            spec = thinker.decode(embeds, cache, -1, 7, "self_spec")
            assert spec == ar
            assert all(i < 30 for i in ar)
            mx.eval(draft_block(thinker, cache, 1))
            for x, y in zip(cache, baseline):
                for a, b in zip(x.state, y.state):
                    np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=2e-5)


def test_temporal_sampling_and_decoder_state_are_local():
    model = tiny_model()
    speech = SpeechStream(model, "english")
    speech.push([1, 2])
    speech.push([3, 4, 5], final=True)
    assert list(speech.pending) == [1, 2, 3, 4, 16, 5, 15]
    assert (
        speech.decoder.pre_conv.conv.weight is model.speech_decoder.pre_conv.conv.weight
    )
    streams = [
        model.stream_audio("hello Paris", max_talker_steps=2, seed=7) for _ in range(2)
    ]
    for _ in range(2):
        left, right = [next(stream) for stream in streams]
        assert left.shape == (1920,) and mx.isfinite(left).all().item()
        np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
    assert list(streams[0]) == []


def test_live_input_clock(monkeypatch, capsys):
    model = tiny_model()
    monkeypatch.setattr(type(model.thinker), "decode", lambda *args: [7, 9])
    live = LiveSession(model, max_frames=1)
    assert live.start_async().resolve().audio.size == 9600
    live.feed(np.zeros(9256, np.float32))
    assert not live.frames_ready
    live.feed(np.zeros(500, np.float32))
    assert live.frames_ready == 1
    frame = live.step_async().resolve()
    assert frame.done and frame.audio.size == 9600 and len(live.buffer) == 156
    live.synchronize_decoder()
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("enabled", [True, False])
def test_live_room_noise_reaches_thinker_as_silence(monkeypatch, capsys, enabled):
    model = tiny_model()
    monkeypatch.setattr(type(model.thinker), "decode", lambda *args: [7, 9])
    live = LiveSession(model, debug=True, silence_gate=enabled)
    received = []
    step = live.call.step

    def capture(wave):
        received.append(np.asarray(wave))
        return step(wave)

    monkeypatch.setattr(live.call, "step", capture)
    noise = np.random.default_rng(0).normal(0, 10 ** (-49 / 20), 9600).astype("f")
    voice = noise + 0.03 * np.sin(2 * np.pi * 400 * np.arange(9600) / 24000)
    live.feed(np.concatenate([noise, voice, noise, noise]).astype("f"))
    while live.frames_ready:
        live.step_async().resolve()
    assert live.call.seq == len(received) == 4
    assert all(wave.shape == (6400,) for wave in received)
    assert np.std(received[1]) > 0.02  # Quiet speech.
    assert np.any(received[2])  # One chunk of trailing audio.
    assert np.all(received[0] == 0) == enabled
    assert np.all(received[3] == 0) == enabled
    logs = capsys.readouterr().err
    assert logs.count("16k_rms=-inf dBFS gated=True") == (2 if enabled else 0)
    assert "all-zero input" not in logs
    live.synchronize_decoder()


def test_silence_gate_protects_short_syllables_and_peaks():
    gate = _SilenceGate()
    samples = np.zeros(6400, np.float32)
    samples[320 : 4 * 320] = 0.02  # 60 ms above threshold, quiet overall.
    assert not gate.should_gate(samples)
    assert not gate.should_gate(np.zeros_like(samples))
    assert gate.should_gate(np.zeros_like(samples))
    samples.fill(0)
    samples[100] = 0.15
    assert not gate.should_gate(samples)
    samples[100] = np.nan
    with pytest.raises(ValueError, match="Nonfinite"):
        gate.should_gate(samples)


def test_silence_gate_only_adapts_to_steady_noise():
    gate = _SilenceGate()
    fixed = _SilenceGate(-42)
    variable = np.repeat([0.003, 0.05] * 10, 320)
    steady = np.full(6400, 0.02)
    for _ in range(8):
        gate.should_gate(variable)
    assert gate.threshold_db == -40
    for _ in range(12):
        gate.should_gate(steady)
        fixed.should_gate(steady)
    assert gate.should_gate(steady)
    assert gate.threshold_db == -28
    assert fixed.threshold_db == -42 and not fixed.should_gate(steady)
    with pytest.raises(ValueError, match="silence_threshold_db"):
        _SilenceGate(float("nan"))


def test_live_debug_separates_mic_model_and_synthesis(monkeypatch, capsys):
    model = tiny_model()
    replies = iter([[7, 9]] * 6 + [[5, 1, 8, 9]])
    monkeypatch.setattr(type(model.thinker), "decode", lambda *args: next(replies))
    live = LiveSession(model, debug=True, max_talker_steps=1)
    live.feed(np.zeros(6 * 9600, np.float32))
    while live.frames_ready:
        live.step_async().resolve()
    logs = capsys.readouterr()
    assert logs.err.count("all-zero input") == 1
    assert "state=listen" in logs.err and "output=none" in logs.err
    live.feed(np.full(9600, 0.5, np.float32))
    frame = live.step_async().resolve()
    assert frame.text == "hello\n"
    logs = capsys.readouterr()
    assert "chunk=6 mic_rms=-6.0dBFS peak=-6.0dBFS 16k_rms=-6.0dBFS" in logs.err
    assert "state=response text_tokens=1 turn_eos=True" in logs.err
    assert "output=80ms" in logs.err and "step=" in logs.err
    assert "hello" not in logs.err and not logs.out
    live.synchronize_decoder()


@pytest.fixture(scope="module")
def paired_model():
    if not os.getenv("LLADA_LIVE_PATH"):
        pytest.skip("Set LLADA_LIVE_PATH to the paired checkpoint")
    return load_model(os.environ["LLADA_LIVE_PATH"], strict=True)


@pytest.mark.requires_weights
def test_real_speech_round_trip(paired_model):
    model = paired_model
    audio = model.generate(text="What is the capital of France?", language="en").audio
    result = model.generate(audio, sample_rate=24000)
    assert "paris" in result.text.lower()
    assert result.sample_rate == 24000 and result.audio.size % 1920 == 0
    assert (
        mx.isfinite(result.audio).all().item()
        and result.audio.abs().max().item() > 0.01
    )


@pytest.mark.requires_weights
def test_real_live_reply_over_background_noise(paired_model):
    question = paired_model.generate(
        text="Can you count from one to five?", language="en"
    ).audio
    # A live mic keeps sending room noise during the pauses on both sides.
    mic = np.pad(np.asarray(question), (5 * 9600, 8 * 9600))
    mic += np.random.default_rng(0).normal(0, 10 ** (-49 / 20), mic.shape)
    live = LiveSession(paired_model)
    live.feed(mic)
    frames = []
    while live.frames_ready:
        frames.append(live.step_async().resolve())
    live.synchronize_decoder()
    assert "five" in "".join(frame.text for frame in frames).lower()
    assert mx.concatenate([frame.audio for frame in frames]).abs().max().item() > 0.01
