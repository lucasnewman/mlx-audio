"""Offline Realtime1-Mini regressions with tiny dense and MoE backbones."""

import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mlx_audio import stt, vad
from mlx_audio.convert import build_quant_predicate
from mlx_audio.lm.convert import quantize_model
from mlx_audio.registry import classify_model
from mlx_audio.stt.models import fish_omni
from mlx_audio.stt.models.fish_omni.encoder import AudioEncoder, log_mel
from mlx_audio.stt.streaming import StreamingSession
from mlx_audio.utils import get_model_category, get_model_name_parts
from mlx_audio.vad.models import fish_atd
from mlx_audio.vad.models.fish_atd.decode import (
    BACKGROUND,
    EAGER,
    END,
    FALLBACK,
    RESUMED,
    SILENT,
    SPEAK,
    TAKEN,
    Aggregator,
    DecodeConfig,
    TurnState,
)


def tiny_config(atd=False):
    config = {
        "audio_encoder_config": {
            "d_model": 32,
            "encoder_attention_heads": 2,
            "encoder_ffn_dim": 64,
            "encoder_layers": 2,
            "downsample_hidden_size": 4,
            "output_dim": 64,
            "attention_window_size": [15, 0],
        },
        "text_config": {
            "hidden_size": 64,
            "vocab_size": 64,
            "num_hidden_layers": 4,
            "intermediate_size": 128,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "linear_num_value_heads": 2,
            "linear_num_key_heads": 1,
            "linear_key_head_dim": 32,
            "linear_value_head_dim": 32,
            "tie_word_embeddings": atd,
            "rope_parameters": {"rope_type": "default", "rope_theta": 1e7},
        },
    }
    if atd:
        config["model_type"] = "fish_atd"
        config["turn_detection"] = {
            "turn_token_names": [*BACKGROUND, *FALLBACK],
            "turn_token_ids": list(range(8)),
            "state_token_ids": {"playing": 8, "idle": 9},
            "audio_start_token_id": 10,
            "audio_end_token_id": 11,
            "turn_slot_token_id": 12,
            "mel_calibration": {"floor": -6.5584, "norm_offset": 4, "norm_scale": 4},
            "decode_defaults": {},
        }
    else:
        config.update(
            model_type="fish_omni",
            audio_pad_token_id=1,
            eos_token_id=2,
            fish_audio_frontend={
                "n_mels": 128,
                "sample_rate": 16000,
                "n_fft": 400,
                "win_length": 400,
                "hop_length": 160,
                "pad_multiple": 640,
                "mel_center": False,
            },
        )
        config["text_config"].update(
            num_experts=4,
            num_experts_per_tok=2,
            moe_intermediate_size=64,
            shared_expert_intermediate_size=64,
        )
    return config


@pytest.mark.parametrize(
    "part,kind,model_type",
    [("atd", "vad", "fish_atd"), ("thinker", "stt", "fish_omni")],
)
def test_routing(part, kind, model_type):
    repo = "fishaudio/realtime1-mini-" + part
    assert classify_model(model_type, repo) == kind
    assert classify_model("", repo) == kind
    assert get_model_category(model_type, get_model_name_parts(repo)) == kind


def test_continuous_mel_and_causal_cache():
    rng = np.random.default_rng(5)
    pcm = rng.standard_normal(48240).astype(np.float32)
    mel = log_mel(pcm)
    blocks = [log_mel(pcm[i : i + 16240]) for i in range(0, 48000, 16000)]
    np.testing.assert_allclose(mx.concatenate(blocks), mel, atol=1e-5)
    encoder = AudioEncoder(
        fish_omni.ModelConfig.from_dict(tiny_config()).audio_encoder_config
    )

    def stream(parts):
        cache = encoder.make_cache()
        outputs = [encoder(part, cache) for part in parts[:-1]]
        # Both layouts evict on the final block. Its first token needs the
        # 15 most recent keys and values in its 16-token attention window.
        retained = [x[..., -15:, :] for x in cache[0].state]
        outputs.append(encoder(parts[-1], cache))
        for expected, actual in zip(retained, cache[0].state, strict=True):
            np.testing.assert_array_equal(actual[..., :15, :], expected)
        streamed = mx.concatenate(outputs, axis=1)
        assert streamed.shape == (1, 39, 64)
        assert cache[0].offset == 39 and cache[0].size() == 16
        return streamed

    # Eviction changes the attention width, which can change rounding on Metal.
    # Compare against a single pass on CPU, then vary how we fill the cache
    # while keeping the final block's attention width fixed on the default device.
    with mx.stream(mx.cpu):
        np.testing.assert_allclose(stream(blocks), encoder(mel), atol=2e-5)
    np.testing.assert_allclose(
        stream(blocks), stream([mel[:200], mel[200:]]), atol=2e-5
    )
    assert encoder(mel[:109]).shape[1] == 15


def test_fish_source_layout_and_idempotence():
    config = tiny_config()
    model = fish_omni.Model(fish_omni.ModelConfig.from_dict(config))
    assert "rope_type" in config["text_config"]["rope_parameters"]
    layer = "model.language_model.layers.0."
    weights = {
        "model.language_model.embed_tokens.weight": mx.ones((64, 64)),
        "audio_encoder.conv2d1.weight": mx.zeros((4, 1, 3, 3)),
        "lm_head.weight": mx.ones((64, 64)),
        "mtp.fc.weight": mx.zeros((64, 128)),
        layer + "linear_attn.conv1d.weight": mx.zeros((128, 1, 4)),
        layer + "input_layernorm.weight": mx.zeros(64),
        layer
        + "mlp.experts.gate_up_proj": mx.concatenate(
            [mx.ones((4, 64, 64)), mx.zeros((4, 64, 64))], axis=1
        ),
        layer + "mlp.experts.down_proj": mx.ones((4, 64, 64)),
    }
    out = model.sanitize(weights)
    assert model.sanitize(out) is out
    expected = dict(tree_flatten(model.parameters()))
    assert "mtp.fc.weight" not in out
    for name, value in out.items():
        assert value.shape == expected[name].shape
    layer = "language_model.model.layers.0."
    assert mx.all(out[layer + "input_layernorm.weight"] == 1)
    assert mx.all(out[layer + "mlp.switch_mlp.gate_proj.weight"] == 1)
    assert mx.all(out[layer + "mlp.switch_mlp.up_proj.weight"] == 0)


def test_turn_rules():
    cfg = DecodeConfig()
    agg, turn = Aggregator(cfg), TurnState(cfg)
    assert turn.step(EAGER) == SILENT
    probs = dict.fromkeys(FALLBACK, 0.0)
    probs[TAKEN] = 0.35
    assert agg.step(SPEAK, probs) == SPEAK
    assert turn.step(agg.step(SPEAK, probs)) == TAKEN
    assert agg.step(TAKEN, probs) == SPEAK
    assert turn.step(EAGER) == EAGER
    assert turn.step(SPEAK) == RESUMED
    assert turn.step(EAGER) == EAGER
    assert [turn.step(SILENT) for _ in range(3)] == [SILENT, SILENT, END]
    assert turn.step(TAKEN) == TAKEN
    assert [turn.step(SILENT) for _ in range(6)] == [SILENT] * 5 + [END]


def test_atd_session(tmp_path):
    config = tiny_config(atd=True)
    model = fish_atd.Model(fish_atd.ModelConfig.from_dict(config))
    (tmp_path / "config.json").write_text(json.dumps(config))
    model.save_weights(str(tmp_path / "model.safetensors"))
    model = vad.load(tmp_path, strict=True)
    pcm = np.random.default_rng(9).normal(0, 0.1, 3 * 5120 + 240).astype(np.float32)
    opts = {"preroll_chunks": 1, "soft_reset_chunks": 1, "hard_reset_chunks": 3}
    expected = list(model.generate(pcm, **opts))
    assert [r.ctx_chunk for r in expected] == [1, 2, 0]
    assert expected[1].reset_reason == "hard"
    assert len(expected[0].probs) == 8 and sum(
        expected[0].probs.values()
    ) == pytest.approx(1, abs=5e-5)
    session = model.create_streaming_session(**opts)
    with pytest.raises(ValueError, match="5360"):
        session.step(pcm[:5120])
    assert session.step(pcm[:5360]) == expected[0]
    assert session.step(pcm[5360:10480]) == expected[1]
    session.reset()
    assert session.step(pcm[:5360], playing=True).logits != expected[0].logits


@pytest.mark.requires_weights
def test_atd_release_fixtures():
    """Set FISH_ATD_PATH to a complete local snapshot including examples/."""
    if not (path := os.getenv("FISH_ATD_PATH")):
        pytest.skip("FISH_ATD_PATH is not set")
    path = Path(path)
    model = vad.load(path, strict=True)
    for name, preroll in (("preroll0", 0), ("preroll4", 4), ("multiturn_reset", 4)):
        examples = path / "examples"
        fixture = examples / f"reference_chunks_{name}.jsonl"
        rows = [json.loads(line) for line in fixture.read_text().splitlines()]
        multi = name == "multiturn_reset"
        resets = {"soft_reset_chunks": 40, "hard_reset_chunks": 50} if multi else {}
        results = model.generate(
            examples / ("sample_multiturn.wav" if multi else "sample_speech.wav"),
            playing=lambda k, rows=rows: rows[k]["state"] == "<|asst_playing|>",
            preroll_chunks=preroll,
            **resets,
        )
        for actual, ref in zip(results, rows, strict=True):
            assert actual.ctx_chunk == ref["ctx_chunk"]
            assert actual.raw_token == ref["raw"]
            assert actual.aggregated_token == ref["aggregated"]
            assert actual.decoded_token == ref["decoded"]
            assert actual.reset_reason == ref["reset_reason"]
            # Fish Audio's quickstart tolerances across BF16 implementations.
            assert actual.probs == pytest.approx(ref["probs"], abs=0.05)
            assert actual.logits == pytest.approx(ref["logits"], abs=0.20)


@pytest.fixture
def thinker(tmp_path):
    from tokenizers import Tokenizer, models

    config = tiny_config()
    model = fish_omni.Model(fish_omni.ModelConfig.from_dict(config))
    (tmp_path / "config.json").write_text(json.dumps(config))
    model.save_weights(str(tmp_path / "model.safetensors"))
    vocab = [
        "[UNK]",
        "<|audio_pad|>",
        "<|im_end|>",
        "<|audio_start|>",
        "<|audio_end|>",
        "</think>",
        "answer",
    ]
    tokenizer = Tokenizer(
        models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token="[UNK]")
    )
    tokenizer.add_special_tokens(vocab[1:6])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "chat_template.jinja").write_text("{{ messages[-1].content }}")
    return stt.load(tmp_path, strict=True)


def test_thinker_streaming_and_file_match(thinker):
    pcm = np.random.default_rng(1).normal(0, 0.1, 32700).astype(np.float32)
    opts = {"enable_thinking": False, "max_tokens": 3}
    session = thinker.create_streaming_session(**opts)
    assert isinstance(session, StreamingSession)
    session.feed(pcm[:16239])
    assert session.step() == [] and session.prompt_tokens == 0
    session.feed(pcm[16239:16240])
    assert session.step() == [] and session.prompt_tokens == 14
    session.feed(pcm[16240:])
    session.close()
    deltas = []
    while not session.done:
        deltas.extend(session.step(max_decode_tokens=1))
    with pytest.raises(RuntimeError):
        session.feed(pcm)
    output = thinker.generate(pcm, **opts)
    assert output.prompt_tokens == session.prompt_tokens == 1 + 26 + 1 + 1
    assert output.text == "".join(deltas).strip()
    assert 1 <= output.generation_tokens <= 3


def test_thinker_hides_thinking_and_stops_on_eos(thinker, monkeypatch):
    def tokens(*args, **kwargs):
        yield from ((t, None) for t in [6, 5, 6, 2, 6])

    monkeypatch.setattr(fish_omni.model, "generate_step", tokens)
    results = list(thinker.generate(np.zeros(400), stream=True))
    assert "".join(r.text for r in results) == "answer"
    assert results[-1].is_final and results[-1].generation_tokens == 4
    with pytest.raises(ValueError, match="placeholder"):
        thinker.generate(np.zeros(400), prompt="<|audio_pad|>")
    with pytest.raises(ValueError, match="nonempty"):
        thinker.generate(np.zeros(0))


def test_thinker_draft_isolation_and_audio_history(thinker):
    # Exercise both the rolling encoder cache and the hybrid recurrent/KV LM.
    thinker.tokenizer.chat_template = (
        "{% for message in messages %}{{ message.content }}{% endfor %}"
    )
    pcm = np.random.default_rng(4).normal(0, 0.1, 35520).astype(np.float32)
    opts = {"enable_thinking": False, "max_tokens": 3}
    session = thinker.create_streaming_session(**opts)
    session.feed(pcm[:22000])
    draft = session.draft()
    draft.step(max_decode_tokens=1)
    draft.cancel()
    session.feed(pcm[22000:])
    answer = session.draft()
    whole = thinker.create_streaming_session(**opts)
    whole.feed(pcm)
    expected = whole.draft()
    for actual_layer, expected_layer in zip(answer._context, expected._context):
        for actual, ref in zip(actual_layer.state, expected_layer.state):
            np.testing.assert_allclose(actual, ref, atol=1e-5)
    while not answer.done:
        answer.step()
    following = answer.next_turn("answer")
    assert following.prefix == [4, 6, 3]
    assert following._cache[-1].offset == expected._context[-1].offset
    following.feed(pcm[:640])
    following.step()
    next_answer = following.draft()
    assert next_answer._context[-1].offset > expected._context[-1].offset
    with pytest.raises(RuntimeError):
        answer.next_turn("answer")


@pytest.mark.parametrize("gate_bits", [None, 4, 8])
def test_thinker_gate_quantization_round_trip(thinker, tmp_path, gate_bits):
    conversion_predicate = build_quant_predicate(thinker)

    def predicate(path, module):
        if gate_bits is not None and path.endswith(("mlp.gate", "shared_expert_gate")):
            # Detect 4-bit gates by their scales and 8-bit gates by layer overrides.
            if gate_bits == 4:
                return True
            return {"group_size": 64, "bits": gate_bits}
        return conversion_predicate(path, module)

    _, config = quantize_model(
        thinker, tiny_config(), group_size=64, bits=4, quant_predicate=predicate
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    thinker.save_weights(str(tmp_path / "model.safetensors"))

    restored = stt.load(tmp_path, strict=True)
    for layer in restored.language_model.model.layers:
        assert layer.mlp.switch_mlp.up_proj.bits == 4
        for gate in (layer.mlp.gate, layer.mlp.shared_expert_gate):
            if gate_bits is None:
                assert isinstance(gate, nn.Linear)
            else:
                assert isinstance(gate, nn.QuantizedLinear)
                assert gate.bits == gate_bits
    ids = mx.array([[1, 3, 4]])
    assert mx.array_equal(restored.language_model(ids), thinker.language_model(ids))


@pytest.mark.parametrize("bits", [4, 8])
def test_live_quantization_uses_thinker_policy(thinker, monkeypatch, bits):
    from types import SimpleNamespace

    from mlx_audio.sts.fish_realtime import load_components

    def load(path, **kwargs):
        assert kwargs == {"lazy": True, "strict": True}
        return thinker

    monkeypatch.setattr(stt, "load", load)
    atd = SimpleNamespace(model_type="fish_atd")
    speech = SimpleNamespace(model_type="fish_speech")
    model, _, _ = load_components("source", atd, speech, thinker_bits=bits)
    assert model.language_model.model.embed_tokens.bits == bits
    for layer in model.language_model.model.layers:
        assert isinstance(layer.mlp.gate, nn.Linear)
        assert isinstance(layer.mlp.shared_expert_gate, nn.Linear)
    assert not hasattr(model.audio_encoder.conv2d1, "scales")
    assert (
        model.generate(
            np.ones(640, dtype=np.float32), enable_thinking=False, max_tokens=1
        ).generation_tokens
        == 1
    )
    with pytest.raises(ValueError, match="full-precision"):
        load_components("converted", atd, speech, thinker_bits=bits)
