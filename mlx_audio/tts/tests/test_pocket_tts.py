"""Compatibility and sampling regressions; no downloaded checkpoints required."""

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from tokenizers import Tokenizer, models, pre_tokenizers

from mlx_audio.tts.models.pocket_tts import Model, ModelConfig, pocket_tts
from mlx_audio.tts.models.pocket_tts.conditioners import (
    CategoricalConditioner,
    ContinuousConditioner,
    TokenizedText,
)
from mlx_audio.tts.models.pocket_tts.convert import (
    _prepare_quantized_modules,
    convert,
    convert_weights,
    load_source_weights,
)
from mlx_audio.tts.models.pocket_tts.flow_lm import FlowLMModel, lsd_decode
from mlx_audio.tts.models.pocket_tts.pocket_tts import (
    prepare_text_prompt,
    split_into_best_sentences,
)
from mlx_audio.tts.models.pocket_tts.weights import _seanet_names


def flat_config():
    return {
        "flow_lm": {
            "d_model": 8,
            "num_heads": 2,
            "num_layers": 1,
            "dim_feedforward": 24,
            "max_period": 10000,
            "n_bins": 8,
            "lut_dim": 8,
            "flow_dim": 8,
            "flow_depth": 1,
            "ldim": 4,
        },
        "mimi": {
            "channels": 1,
            "sample_rate": 16,
            "frame_rate": 2,
            "dimension": 8,
            "quantizer_dimension": 4,
            "quantizer_output_dimension": 8,
            "n_filters": 2,
            "n_residual_layers": 1,
            "ratios": [2],
            "kernel_size": 3,
            "last_kernel_size": 3,
            "residual_kernel_size": 3,
            "dilation_base": 2,
            "compress": 2,
            "transformer_d_model": 8,
            "transformer_num_heads": 2,
            "transformer_num_layers": 1,
            "transformer_layer_scale": 0.01,
            "transformer_context": 16,
            "transformer_max_period": 10000,
            "transformer_dim_feedforward": 16,
        },
    }


@pytest.fixture
def config(tmp_path):
    tok = Tokenizer(
        models.WordLevel(
            {
                "[UNK]": 0,
                "Hello": 1,
                "world": 2,
                ".": 3,
                "!": 4,
                "?": 5,
                "test": 6,
                "Another": 7,
            },
            unk_token="[UNK]",
        )
    )
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.save(str(tmp_path / "tokenizer.json"))
    cfg = flat_config()
    cfg["model_path"] = str(tmp_path)
    return cfg


def test_legacy_defaults_and_nested_roundtrip(config):
    nested = asdict(ModelConfig.from_dict(config))
    for field in ("temp", "lsd_decode_steps", "eos_threshold"):
        nested.pop(field)
    cfg = ModelConfig.from_dict(nested)
    assert (cfg.temp, cfg.lsd_decode_steps, cfg.eos_threshold) == (
        0.7,
        1,
        -4.0,
    )
    assert cfg.flow_lm.transformer.hidden_scale == 3
    assert cfg.mimi.transformer.output_dimensions == (8,)
    assert Model(cfg).flow_lm.transformer.layers[0].linear1.weight.shape == (24, 8)


def test_new_config_fields(config):
    config.update(
        temp=0.8,
        lsd_decode_steps=4,
        eos_threshold=4.0,
        noise_clamp=2.5,
        audio_prompt_min_duration=1,
        audio_prompt_max_duration=10,
        conditioners=[
            {"name": "num_speakers", "type": "lut", "lut": {"n_bins": 31, "dim": 4}}
        ],
        fuser={
            "sum": ["num_speakers"],
            "prepend": ["transcript_in_segment", "speaker_wavs"],
        },
    )
    model = Model(config)
    assert (
        model.temp,
        model.lsd_decode_steps,
        model.eos_threshold,
    ) == (0.8, 4, 4.0)
    assert model.flow_lm.num_speakers.embed.weight.shape == (32, 4)
    assert ModelConfig.from_dict(asdict(model.config)) == model.config


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I wouldn\u2019t go.", "I wouldn't go."),
        ("It\u2019s \u2018done\u2019 now, really.", "It's 'done' now, really."),
        ("I can't stay here tonight.", "I can't stay here tonight."),
    ],
)
def test_prepare_text_prompt_replaces_curly_apostrophes(text, expected):
    assert pocket_tts.prepare_text_prompt(text)[0].strip() == expected


class CountingBackbone:
    def __init__(self):
        self.calls = []
        self.inputs = []

    def __call__(self, x, cache):
        self.calls.append(cache)
        self.inputs.append(x)
        return x + cache


class RecordingFlow:
    def __init__(self):
        self.conditions = []

    def __call__(self, c, s, t, x):
        self.conditions.append(c)
        return c[:, :2]


def make_flow():
    backbone, sampler = CountingBackbone(), RecordingFlow()
    model = FlowLMModel(None, sampler, backbone, dim=2, ldim=2)
    model.input_linear.weight = mx.eye(2)
    model.out_norm = None
    model.out_eos.weight = mx.ones((1, 2))
    model.out_eos.bias = mx.zeros((1,))
    return model, backbone, sampler


def test_sampling_uses_exactly_one_backbone_pass():
    model, backbone, sampler = make_flow()
    out, eos = model(
        mx.array([[[2.0, 3.0]]]),
        mx.zeros((1, 0, 2)),
        1,
        1,
        0.0,
        None,
        0.0,
    )
    assert backbone.calls == [1]
    assert len(sampler.conditions) == 1
    assert out.tolist() == [[3.0, 4.0]]
    assert eos.item()


def test_multistep_flow_reuses_backbone_condition_and_eos():
    model, backbone, sampler = make_flow()
    out, eos = model(
        mx.array([[[2.0, 3.0]]]),
        mx.zeros((1, 0, 2)),
        1,
        4,
        0.0,
        None,
        9.0,
    )
    assert backbone.calls == [1]
    assert len(sampler.conditions) == 4
    for cond in sampler.conditions:
        assert cond.tolist() == [[3.0, 4.0]]
    assert out.tolist() == [[3.0, 4.0]]
    assert not eos.item()


def test_drifting_predicts_latent_without_time_or_residual():
    model, backbone, _ = make_flow()
    model.flow_type = "drifting"
    noise = mx.array([[0.5, -0.5]])

    def predict(c, s, t, x):
        assert s is None and t is None
        assert mx.array_equal(x, noise).item()
        return c + x

    model.flow_net = predict
    with patch.object(mx.random, "normal", return_value=noise):
        out, eos = model(
            mx.array([[[2.0, 3.0]]]), mx.zeros((1, 0, 2)), 1, 4, 1.0, None, 0.0
        )
    assert backbone.calls == [1]
    assert out.tolist() == [[3.5, 3.5]]
    assert eos.item()


def test_unknown_flow_type_is_rejected(config):
    config["flow_lm"]["flow_type"] = "unknown"
    with pytest.raises(ValueError, match="Unsupported flow type"):
        Model(config)


def test_speaker_condition_only_applies_to_audio_tokens():
    model, backbone, _ = make_flow()
    model.num_speakers = lambda tokens: mx.array([[10.0, 20.0]])
    out = model.backbone(
        mx.array([[[2.0, 3.0]]]), mx.array([[[4.0, 5.0]]]), mx.zeros((1, 1, 2)), 0
    )
    assert out.tolist() == [[[12.0, 23.0]]]
    assert backbone.inputs[0][:, :1].tolist() == [[[4.0, 5.0]]]


def test_speaker_condition_is_cached_after_load_and_refreshed_on_reload(config):
    config["conditioners"] = [
        {"name": "num_speakers", "type": "lut", "lut": {"n_bins": 31, "dim": 4}}
    ]
    model = Model(config)
    weights = dict(tree_flatten(model.parameters()))
    weights["flow_lm.num_speakers.embed.weight"] = mx.full((32, 4), 2.0)
    weights["flow_lm.num_speakers.output_proj.weight"] = mx.ones((8, 4))
    project = CategoricalConditioner.__call__
    with patch.object(
        CategoricalConditioner, "__call__", autospec=True, side_effect=project
    ) as calls:
        model.load_weights(list(weights.items()), strict=True)
        assert calls.call_count == 1
        assert mx.array_equal(
            model.flow_lm._conditioning_embedding, mx.full((1, 8), 8.0)
        ).item()

        # Prefill and successive audio steps only add the materialized vector.
        state = model.init_state()
        sentence = pocket_tts._Sentence(mx.array([[1, 2]]), 3, 3)
        frames = list(model._decode_sentence(state, sentence))
        assert len(frames) == 3
        assert calls.call_count == 1
        assert set(dict(tree_flatten(model.parameters()))) == set(weights)

        model.load_weights(
            [("flow_lm.num_speakers.output_proj.weight", mx.full((8, 4), 3.0))],
            strict=False,
        )
        assert calls.call_count == 2
        assert mx.array_equal(
            model.flow_lm._conditioning_embedding, mx.full((1, 8), 24.0)
        ).item()


@pytest.mark.parametrize("quantize", [False, True])
def test_live_updates_discard_phonon_weights_and_refresh_conditioning(config, quantize):
    config["conditioners"] = [
        {"name": "num_speakers", "type": "lut", "lut": {"n_bins": 2, "dim": 32}}
    ]
    model = Model(config)
    model.load_weights(tree_flatten(model.parameters()))
    old = model._ensure_phonon_warmup()
    model._compiled_block = object()
    speaker = model.flow_lm.num_speakers
    if quantize:
        nn.quantize(
            model,
            bits=4,
            group_size=32,
            class_predicate=lambda name, _: name == "flow_lm.num_speakers.output_proj",
        )
        assert isinstance(speaker.output_proj, nn.QuantizedLinear)
    else:
        projection = {"weight": mx.zeros_like(speaker.output_proj.weight)}
        model.update({"flow_lm": {"num_speakers": {"output_proj": projection}}})

    assert model._compiled_block is None
    assert model._phonon_warmup is None
    assert old._cancelled.is_set()
    assert model._ensure_phonon_warmup() is not old
    np.testing.assert_array_equal(
        model.flow_lm._conditioning_embedding, speaker(mx.array([1]))
    )


def test_lsd_matches_reference_update():
    x = mx.array([[1.0, 2.0]])
    calls = []

    def velocity(s, t, current):
        calls.append((s.item(), t.item()))
        return current + s + t

    expected = x
    for i in range(4):
        expected = expected + (expected + i / 4 + (i + 1) / 4) / 4
    actual = lsd_decode(velocity, x, 4)
    assert mx.array_equal(actual, expected).item()
    assert calls == [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]


def test_stored_speaker_latents_are_projected(config, tmp_path):
    model = Model(config)
    model.speaker_proj_weight = mx.eye(8)
    voice = tmp_path / "voice.safetensors"
    latents = mx.arange(16).reshape(1, 8, 2).astype(mx.float32)
    mx.save_safetensors(str(voice), {"speaker_wavs": latents})
    with patch.object(Model, "_prefill_flow_cache") as prefill:
        model.get_state_for_audio_prompt(voice)
    assert mx.array_equal(prefill.call_args.args[1], latents.transpose(0, 2, 1)).item()


def test_overrides_restore_when_prompt_loading_fails(config):
    model = Model(config)
    with pytest.raises(ValueError, match="positive integer"):
        next(model.generate("Hello", lsd_decode_steps=0, temperature=0.2))
    assert (model.temp, model.lsd_decode_steps) == (0.7, 1)


def test_interleaved_generators_keep_their_own_sampling_params(config, monkeypatch):
    model = Model(config)
    defaults = model._sampling_params()
    monkeypatch.setattr(model, "_load_audio_prompt", lambda prompt: mx.zeros((1, 0, 8)))
    seen = []

    def record(*args):
        steps, std, clamp, threshold = args[-5:-1]
        seen.append(
            (
                steps,
                std.item(),
                None if clamp is None else clamp.item(),
                threshold.item(),
            )
        )
        return model.flow_lm.sample_block(*args)

    model._compiled_block = record

    def stream(**options):
        return model.generate(
            "Hello world.", stream=True, streaming_interval=0.1, **options
        )

    first = stream(
        temperature=0.2, lsd_decode_steps=2, noise_clamp=1.5, eos_threshold=100
    )
    second = stream(temperature=0.9, eos_threshold=200)
    try:
        next(first)
        assert model._sampling_params() == defaults
        next(second)
        first.close()
        next(second)
        assert seen == [
            (2, pytest.approx(math.sqrt(0.2)), 1.5, 100),
            (1, pytest.approx(math.sqrt(0.9)), None, 200),
            (1, pytest.approx(math.sqrt(0.9)), None, 200),
        ]
    finally:
        first.close()
        second.close()
    assert model._sampling_params() == defaults
    third = stream()
    next(third)
    third.close()
    assert seen[-1] == (
        defaults.lsd_decode_steps,
        pytest.approx(math.sqrt(defaults.temperature)),
        defaults.noise_clamp,
        defaults.eos_threshold,
    )


@pytest.mark.parametrize(
    "interval,expected", [(0, [8, 8, 8, 0]), (0.75, [16, 8]), (2, [24])]
)
def test_chunk_buffer_keeps_frames_and_final_marker(
    config, monkeypatch, interval, expected
):
    model = Model(config)
    monkeypatch.setattr(model, "_load_audio_prompt", lambda prompt: mx.zeros((1, 0, 8)))
    frames = [mx.arange(start, start + 8) for start in range(0, 24, 8)]
    monkeypatch.setattr(model, "generate_audio_stream", lambda **kwargs: iter(frames))
    parts = list(model.generate("Hello", stream=True, streaming_interval=interval))
    assert [part.samples for part in parts] == expected
    assert [part.segment_idx for part in parts] == list(range(len(parts)))
    assert [part.is_final_chunk for part in parts] == [False] * (len(parts) - 1) + [
        True
    ]
    np.testing.assert_array_equal(
        mx.concatenate([part.audio for part in parts]), np.arange(24)
    )


def test_native_weights_are_unchanged(config):
    model = Model(config)
    weights = dict(tree_flatten(model.parameters()))
    assert model.sanitize(weights) is weights
    model.load_weights(list(weights.items()), strict=True)


def upstream_weights(model, weights):
    names = _seanet_names("mimi.decoder", model.config.mimi.seanet, False)
    inverse = sorted(((v, k) for k, v in names.items()), key=lambda pair: -len(pair[0]))
    raw = {}
    for key, value in weights.items():
        if key.startswith(("mimi.encoder", "mimi.downsample")):
            continue
        target = key
        if key.startswith("mimi.decoder."):
            for dest, source in inverse:
                if key.startswith(dest + "."):
                    target = source + key[len(dest) :]
                    break
            target = target.replace(".conv.conv.", ".conv.").replace(
                ".convtr.convtr.", ".convtr."
            )
            if value.ndim == 3:
                value = (
                    value.transpose(2, 0, 1)
                    if ".convtr." in target
                    else value.transpose(0, 2, 1)
                )
        elif value.ndim == 3:
            value = value.transpose(0, 2, 1)
        if target.startswith("mimi.upsample."):
            target = target.replace(".convtr.convtr.convtr.", ".convtr.convtr.")
        target = target.replace(
            "flow_lm.conditioner.",
            "flow_lm.condition_provider.conditioners.transcript_in_segment.",
        )
        for name in ("num_speakers", "duration_delta", "voice_name"):
            target = target.replace(
                f"flow_lm.{name}.",
                f"flow_lm.condition_provider.conditioners.{name}.",
            )
        raw[target] = value
    return raw


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_upstream_decoder_mapping_and_optional_encoders(config, dtype):
    model = Model(config)
    weights = {k: v.astype(dtype) for k, v in tree_flatten(model.parameters())}
    raw = upstream_weights(model, weights)
    sanitized = convert_weights(model, raw)
    assert model.mimi.encoder is None
    for key, value in sanitized.items():
        assert value.dtype == weights[key].dtype, key
        assert mx.array_equal(value, weights[key]).item(), key
    model.load_weights(list(sanitized.items()), strict=True)
    with pytest.raises(ValueError, match="omits the speaker encoder"):
        model._encode_audio(mx.zeros((1, 1, 16)))
    assert model.sanitize(sanitized) is sanitized


@pytest.mark.parametrize("num_layers", [6, 9])
@pytest.mark.parametrize("model_type", [None, "gradium_phonon_tts"])
def test_official_checkpoint_loads_and_converts(
    config, tmp_path, num_layers, model_type
):
    from mlx_audio.tts.utils import load

    config["flow_lm"].update(num_layers=num_layers, time_rms_norm="rms", gelu="erf")
    config["mimi"].update(encoder_enabled=False, gelu="erf")
    config["conditioners"] = [
        {"name": "num_speakers", "type": "lut", "lut": {"n_bins": 31, "dim": 4}},
        {
            "name": "duration_delta",
            "type": "continuous",
            "continuous": {"dim": 4, "scale_factor": 1000.0, "max_period": 10000.0},
        },
    ]
    config["fuser"] = {"sum": ["num_speakers", "duration_delta"]}
    model = Model(config)
    weights = {
        key: value.astype(mx.bfloat16) if key.startswith("flow_lm.") else value
        for key, value in tree_flatten(model.parameters())
    }
    raw = upstream_weights(model, weights)
    raw["flow_lm.condition_provider.conditioners.duration_delta.learnt_padding"] = (
        mx.zeros((1, 1, 8))
    )
    mx.save_safetensors(str(tmp_path / "model.safetensors"), raw)
    mx.save_safetensors(
        str(tmp_path / "default-voice.safetensors"),
        {"speaker_wavs": mx.ones((1, 8, 2))},
    )
    config.pop("model_path")
    if model_type is not None:
        config["model_type"] = model_type
    (tmp_path / "config.json").write_text(json.dumps(config))

    # Resolve the architecture from the config, independently of the folder name.
    loaded = load(tmp_path, strict=True)
    loaded_weights = dict(tree_flatten(loaded.parameters()))
    assert loaded_weights.keys() == weights.keys()
    for key, value in weights.items():
        assert loaded_weights[key].dtype == value.dtype, key
        assert mx.array_equal(loaded_weights[key], value).item(), key
    assert loaded.mimi.encoder is None
    assert loaded._resolve_audio_prompt(None, None, False) == (
        tmp_path / "default-voice.safetensors"
    )
    assert loaded._resolve_audio_prompt("default", None, False) == (
        tmp_path / "default-voice.safetensors"
    )
    expected_condition = loaded.flow_lm.num_speakers(mx.array([1]))
    expected_condition += loaded.flow_lm.duration_delta(mx.array([0.0]))
    assert mx.array_equal(
        loaded.flow_lm._conditioning_embedding, expected_condition
    ).item()

    # Servers preload on one thread and synthesize on an audio worker. Private
    # cached arrays must not retain unevaluated work on the loading stream.
    def generate_on_worker():
        mx.random.seed(0)
        audio = next(loaded.generate("Hello world.")).audio
        mx.eval(audio)
        return audio

    with ThreadPoolExecutor(max_workers=1) as executor:
        audio = executor.submit(generate_on_worker).result(timeout=30)
    assert audio.size > 0 and mx.all(mx.isfinite(audio)).item()

    destination = tmp_path.with_name(tmp_path.name + "-converted")
    convert(str(tmp_path), mlx_path=str(destination))
    converted = load(destination, strict=True)
    mx.random.seed(0)
    converted_audio = next(converted.generate("Hello world.")).audio
    assert mx.array_equal(audio, converted_audio).item()


@pytest.mark.parametrize("built_in", [True, False], ids=["4.5m", "6.8m-and-13m"])
def test_small_phonon_checkpoint(config, tmp_path, built_in):
    from mlx_audio.tts.utils import load

    config["mimi"].update(
        encoder_enabled=False, decoder_dimension=4, transformer_d_model=4
    )
    if built_in:
        harper = "4SZHfMpw-p46Ywgs.ba7a5a45@300"
        tilly = "4rdlkbxRv4m3UQTW.ba7a5a45@300"
        config["flow_lm"]["lut_dim"] = 4
        config["conditioners"] = [
            {
                "name": "voice_name",
                "type": "lut",
                "lut": {
                    "n_bins": 2,
                    "dim": 4,
                    "possible_values": [harper, tilly],
                    "default_value": tilly,
                },
            }
        ]
        config["fuser"] = {"sum": ["voice_name"], "prepend": ["transcript_in_segment"]}
    else:
        config["model_type"] = "gradium_phonon_tts"
        config["flow_lm"]["flow_type"] = "drifting"
        mx.save_safetensors(
            str(tmp_path / "default-voice.safetensors"),
            {"speaker_wavs": mx.ones((1, 8, 2))},
        )

    model = Model(config)
    raw = upstream_weights(model, dict(tree_flatten(model.parameters())))
    assert raw["mimi.upsample.convtr.convtr.weight"].shape == (8, 1, 8)
    assert raw["mimi.decoder_transformer.input_proj.weight"].shape == (4, 8)
    assert raw["mimi.decoder.model.0.conv.weight"].shape == (4, 4, 3)
    assert not any("decoder_transformer.output_projs" in k for k in raw)
    if built_in:
        assert "speaker_proj_weight" not in raw
        assert raw[
            "flow_lm.condition_provider.conditioners.voice_name.embed.weight"
        ].shape == (3, 4)
        raw["flow_lm.emb_stats_steps"] = mx.array(42)
    else:
        assert raw["speaker_proj_weight"].shape == (8, 8)
        assert not any("time_embed" in k for k in raw)
    mx.save_safetensors(str(tmp_path / "model.safetensors"), raw)
    config.pop("model_path")
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded = load(tmp_path, strict=True)
    assert ModelConfig.from_dict(asdict(loaded.config)) == loaded.config

    def generate(voice=None, stream=False):
        mx.random.seed(0)
        chunks = list(
            loaded.generate(
                "Hello world.", voice=voice, stream=stream, streaming_interval=0.1
            )
        )
        if stream:
            assert len(chunks) > 1 and chunks[-1].is_final_chunk
        return mx.concatenate([c.audio for c in chunks])

    audio = generate()
    assert audio.size > 0 and mx.all(mx.isfinite(audio)).item()
    assert mx.array_equal(audio, generate("default", stream=True)).item()
    if built_in:
        state = loaded.get_state_for_audio_prompt("Tilly")
        assert loaded._get_flow_cache_num_frames(state) == 0
        expected = loaded.flow_lm.voice_name(mx.array([1]))
        assert mx.array_equal(state["voice_embedding"], expected).item()
        assert mx.array_equal(audio, generate("Tilly")).item()
        other = generate("harper")
        assert not mx.array_equal(audio, other).item()
        assert mx.array_equal(other, generate(harper)).item()
        assert mx.array_equal(audio, generate()).item()
        with pytest.raises(ValueError, match="Harper, Tilly"):
            generate("unknown")
        with pytest.raises(ValueError, match="built-in voices"):
            generate("hf://example/voice/prompt.safetensors")
        with pytest.raises(ValueError, match="ref_audio"):
            next(loaded.generate("Hello", ref_audio="missing.wav"))


@pytest.mark.parametrize("mode", ["rms", "rms_var"])
def test_timestep_normalization_matches_formula(config, mode):
    config["flow_lm"].update(flow_dim=4, time_rms_norm=mode)
    norm = Model(config).flow_lm.flow_net.time_embed[0].mlp[3]
    norm.alpha = mx.full((4,), 2.0)
    values = np.array([[1.0, 2.0, 4.0, 8.0]], dtype=np.float32)
    denominator = (
        np.mean(values**2, axis=-1, keepdims=True)
        if mode == "rms"
        else np.var(values, axis=-1, keepdims=True, ddof=1)
    )
    expected = values * 2 / np.sqrt(denominator + 1e-5)
    np.testing.assert_allclose(np.array(norm(mx.array(values))), expected, rtol=1e-6)


def test_continuous_conditioning_matches_sinusoidal_formula():
    conditioner = ContinuousConditioner(dim=4, output_dim=4, scale_factor=2.0)
    values = mx.array([0.0, 1.0])
    expected = np.array(
        [
            [1.0, 1.0, 0.0, 0.0],
            [math.cos(2.0), math.cos(0.0002), math.sin(2.0), math.sin(0.0002)],
        ]
    )
    np.testing.assert_allclose(np.array(conditioner(values)), expected, atol=1e-6)


@pytest.mark.parametrize("gelu", ["erf", "tanh"])
def test_codec_gelu_matches_config(config, gelu):
    from mlx_audio.codec.models.mimi.modules.transformer import MlpNoGating

    config["mimi"]["gelu"] = gelu
    codec_config = Model(config).mimi.decoder_transformer.transformer.cfg
    layer = MlpNoGating(replace(codec_config, d_model=4, dim_feedforward=4))
    layer.linear1.weight = layer.linear2.weight = mx.eye(4)
    values = np.array([[-2.0, -1.0, 1.0, 2.0]], dtype=np.float32)
    if gelu == "erf":
        expected = (
            0.5
            * values
            * (1 + np.array([[math.erf(x / math.sqrt(2)) for x in values[0]]]))
        )
    else:
        expected = (
            0.5
            * values
            * (1 + np.tanh(math.sqrt(2 / math.pi) * (values + 0.044715 * values**3)))
        )
    np.testing.assert_allclose(np.array(layer(mx.array(values))), expected, atol=1e-6)


def test_loader_does_not_merge_voice_files(config, tmp_path):
    mx.save_safetensors(str(tmp_path / "model.safetensors"), {"weight": mx.ones((1,))})
    mx.save_safetensors(
        str(tmp_path / "alba.safetensors"), {"audio_prompt": mx.ones((1,))}
    )
    assert list(load_source_weights(tmp_path)) == ["weight"]


def test_runtime_loader_requires_converted_weights(config, tmp_path):
    from mlx_audio.tts.utils import load

    (tmp_path / "config.json").write_text(
        json.dumps({**config, "model_type": "pocket_tts"})
    )
    (tmp_path / "model.q8.gguf").write_bytes(b"conversion-only input")
    with pytest.raises(FileNotFoundError, match="No weight files"):
        load(str(tmp_path), strict=True)


def test_bundled_latents_work_without_encoder(config, tmp_path):
    config["mimi"]["encoder_enabled"] = False
    model = Model(config)
    assert model.mimi.encoder is None
    assert model.speaker_proj_weight.shape == (8, 8)
    assert model.sample_rate == 16
    model.speaker_proj_weight = mx.arange(64).reshape(8, 8).astype(mx.float32)
    latents = mx.arange(16).reshape(1, 8, 2).astype(mx.float32)
    voice = tmp_path / "voice.safetensors"
    mx.save_safetensors(str(voice), {"speaker_wavs": latents})
    with patch.object(Model, "_prefill_flow_cache") as prefill:
        model.get_state_for_audio_prompt(voice)
    expected = latents.transpose(0, 2, 1) @ model.speaker_proj_weight.T
    assert mx.array_equal(prefill.call_args.args[1], expected).item()
    with pytest.raises(ValueError, match="omits the speaker encoder"):
        model._encode_audio(mx.ones((1, 1, 16)))


def test_legacy_reference_audio_uses_main_encoder(config):
    model = Model(config)
    model.speaker_proj_weight = mx.eye(8)
    audio = mx.ones((1, 1, 16))
    latents = model.mimi.encode_to_latent(audio).transpose(0, 2, 1)
    # Metal may round even an identity projection, so include it in the oracle.
    expected = latents @ model.speaker_proj_weight.T
    actual = model._encode_audio(audio)
    assert mx.array_equal(actual, expected).item()


def test_prompt_duration_limits(config):
    config.update(audio_prompt_min_duration=0.5, audio_prompt_max_duration=1.0)
    model = Model(config)
    with pytest.raises(ValueError, match="at least"):
        model.get_state_for_audio_prompt(mx.ones((4,)))
    with patch.object(
        Model, "_encode_audio", return_value=mx.ones((1, 2, 8))
    ) as encode:
        model.get_state_for_audio_prompt(mx.ones((32,)))
    assert encode.call_args.args[0].shape[-1] == 16


def test_upstream_seanet_indices():
    cfg = ModelConfig.from_dict(flat_config()).mimi.seanet
    assert _seanet_names("mimi.encoder", cfg, True) == {
        "mimi.encoder.model.0": "mimi.encoder.init_conv1d",
        "mimi.encoder.model.1.block.1": "mimi.encoder.layers.0.residuals.0.block.0",
        "mimi.encoder.model.1.block.3": "mimi.encoder.layers.0.residuals.0.block.1",
        "mimi.encoder.model.3": "mimi.encoder.layers.0.downsample",
        "mimi.encoder.model.5": "mimi.encoder.final_conv1d",
    }
    assert _seanet_names("mimi.decoder", cfg, False) == {
        "mimi.decoder.model.0": "mimi.decoder.init_conv1d",
        "mimi.decoder.model.2": "mimi.decoder.layers.0.upsample",
        "mimi.decoder.model.3.block.1": "mimi.decoder.layers.0.residuals.0.block.0",
        "mimi.decoder.model.3.block.3": "mimi.decoder.layers.0.residuals.0.block.1",
        "mimi.decoder.model.5": "mimi.decoder.final_conv1d",
    }


def test_conversion_infers_source_packing_without_quantization_metadata(config):
    # Packing inference belongs to conversion; normal loading uses exported metadata.
    config["flow_lm"].update(d_model=64, lut_dim=64, flow_dim=64, dim_feedforward=128)
    model = Model(config)
    nn.quantize(
        model,
        group_size=32,
        bits=8,
        class_predicate=lambda p, m: p.startswith("flow_lm.transformer")
        and hasattr(m, "to_quantized"),
    )
    weights = dict(tree_flatten(model.parameters()))
    other = Model(config)
    _prepare_quantized_modules(other, weights)
    other.load_weights(list(other.sanitize(weights).items()), strict=True)
    layer = other.flow_lm.transformer.layers[0].linear1
    assert isinstance(layer, nn.QuantizedLinear)
    assert (layer.bits, layer.group_size) == (8, 32)
    x = mx.ones((1, 64))
    assert mx.array_equal(
        layer(x), model.flow_lm.transformer.layers[0].linear1(x)
    ).item()


def test_missing_decoder_weights_still_fail_strict_loading(config):
    model = Model(config)
    weights = dict(tree_flatten(model.parameters()))
    weights.pop("mimi.decoder.init_conv1d.conv.conv.weight")
    with pytest.raises(ValueError, match="Missing"):
        model.load_weights(list(model.sanitize(weights).items()), strict=True)


@pytest.mark.parametrize(
    "key",
    [
        "flow_lm.condition_provider.conditioners.transcript_in_segment.learnt_padding",
        "flow_lm.condition_provider.conditioners.speaker_wavs.learnt_padding",
        "flow_lm.conditioner.learnt_padding",
    ],
)
def test_unused_padding_weights_are_discarded(config, key):
    model = Model(config)
    weights = dict(tree_flatten(model.parameters()))
    expected_keys = set(weights)
    weights[key] = mx.full((1, 1, 8), 0.25)
    weights = convert_weights(model, weights)
    assert set(weights) == expected_keys
    model.load_weights(list(weights.items()), strict=True)


def test_prefill_skips_sampling_and_preserves_random_sequence(config):
    model = Model(config)
    mx.random.seed(42)
    mx.random.normal((1, model.flow_lm.ldim))
    mx.random.normal((1, model.flow_lm.ldim))
    expected_noise = mx.random.normal((1, model.flow_lm.ldim))
    mx.random.seed(42)
    with patch.object(FlowLMModel, "__call__") as sample:
        state = model.init_state()
        model._prefill_flow_cache(state, mx.ones((1, 3, 8)))
        model._prefill_flow_cache(
            state, model.flow_lm.conditioner(TokenizedText(mx.array([[1, 2]])))
        )
    sample.assert_not_called()
    assert model._get_flow_cache_num_frames(state) == 5
    assert mx.array_equal(
        mx.random.normal((1, model.flow_lm.ldim)), expected_noise
    ).item()


def test_prefill_preserves_legacy_float32_promotion(config):
    model = Model(config)
    model.flow_lm.conditioner.embed.weight = (
        model.flow_lm.conditioner.embed.weight.astype(mx.bfloat16)
    )
    tokens = mx.array([[1, 2]])
    old_state, new_state = model.init_state(), model.init_state()
    model.flow_lm(
        sequence=mx.zeros((1, 0, model.flow_lm.ldim)),
        text_embeddings=model.flow_lm.conditioner(TokenizedText(tokens)),
        cache=old_state["flow_cache"],
        lsd_decode_steps=1,
        temp=0.7,
        noise_clamp=None,
        eos_threshold=-4,
    )
    model._prefill_flow_cache(
        new_state, model.flow_lm.conditioner(TokenizedText(tokens))
    )
    for old, new in zip(old_state["flow_cache"], new_state["flow_cache"]):
        assert new.keys.dtype == mx.float32
        assert mx.array_equal(old.keys, new.keys).item()
        assert mx.array_equal(old.values, new.values).item()


def test_bundled_voice_default_and_unknown_voice(config, tmp_path):
    config["mimi"]["encoder_enabled"] = False
    voices = tmp_path / "voices"
    voices.mkdir()
    for name in ("Toby", "Freya"):
        mx.save_safetensors(
            str(voices / f"{name}.safetensors"), {"emb": mx.ones((1, 2, 8))}
        )
    model = Model(config)
    assert model._resolve_audio_prompt(None, None, False).name == "Freya.safetensors"
    assert model._resolve_audio_prompt("freya", None, False).name == "Freya.safetensors"
    with pytest.raises(ValueError, match="Available voices"):
        model._resolve_audio_prompt("af_heart", None, False)
    model.validate_tts_request(input="Hello", voice="freya")
    assert model.supports_tts_batch(voice="freya")
    assert not model.supports_tts_batch(voice=str(voices / "Freya.safetensors"))
    assert not model.supports_tts_batch(voice="hf://example/voices/broken.safetensors")
    assert not model.supports_tts_batch(ref_audio="reference.wav")
    with pytest.raises(ValueError, match="Available voices"):
        model.validate_tts_request(input="Hello", voice="af_heart")


@pytest.mark.parametrize(
    "conversion", [{}, {"quantize": True}, {"dtype": "float16"}, {"dequantize": True}]
)
def test_conversion_preserves_assets_and_packed_weights(config, tmp_path, conversion):
    from mlx_audio.tts.utils import load

    config["flow_lm"].update(d_model=64, lut_dim=64, flow_dim=64, dim_feedforward=128)
    config.update(temp=0.8, weights_name="model.safetensors")
    model = Model(config)
    nn.quantize(
        model,
        group_size=32,
        bits=8,
        class_predicate=lambda p, m: p.startswith("flow_lm.transformer")
        and hasattr(m, "to_quantized"),
    )
    # Match GGUF imports: packed uint32 weights with float16 scales and other tensors.
    source_weights = {
        k: v.astype(mx.float16) if mx.issubdtype(v.dtype, mx.floating) else v
        for k, v in tree_flatten(model.parameters())
    }
    # Training-only padding must be excluded from converted checkpoints.
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"),
        {
            **source_weights,
            "flow_lm.conditioner.learnt_padding": mx.ones((1, 1, 64), dtype=mx.float16),
        },
    )
    config.pop("model_path")
    (tmp_path / "config.json").write_text(json.dumps(config))
    voices = tmp_path / "voices"
    voices.mkdir()
    mx.save_safetensors(str(voices / "Freya.safetensors"), {"emb": mx.ones((1, 2, 64))})
    dest = tmp_path.with_name(tmp_path.name + "-converted")
    convert(str(tmp_path), mlx_path=str(dest), **conversion)
    with (
        patch(
            "mlx_audio.tts.models.pocket_tts.convert.load_source_weights",
            side_effect=AssertionError("conversion-only source loader"),
        ),
        patch(
            "mlx_audio.tts.models.pocket_tts.convert._prepare_quantized_modules",
            side_effect=AssertionError("conversion-only packing inference"),
        ),
    ):
        loaded = load(str(dest), strict=True)
    if not conversion:
        loaded_weights = dict(tree_flatten(loaded.parameters()))
        assert loaded_weights.keys() == source_weights.keys()
        for key, weight in source_weights.items():
            assert loaded_weights[key].dtype == weight.dtype, key
            assert mx.array_equal(loaded_weights[key], weight).item(), key
    assert loaded.temp == 0.8
    assert "flow_lm.conditioner.learnt_padding" not in dict(
        tree_flatten(loaded.parameters())
    )
    assert (
        loaded._resolve_audio_prompt(None, None, False)
        == dest / "voices" / "Freya.safetensors"
    )
    layer = loaded.flow_lm.transformer.layers[0].linear1
    if conversion.get("dequantize"):
        assert isinstance(layer, nn.Linear)
        assert loaded.config.quantization is None
    else:
        assert isinstance(layer, nn.QuantizedLinear)
        assert layer.weight.dtype == mx.uint32
        assert (layer.bits, layer.group_size) == (8, 32)
    assert loaded.flow_lm.conditioner.prepare("Hello world").tokens.shape == (1, 2)


class CharTokenizer:
    """One token per character, with a space kept on the character after it,
    as SentencePiece keeps it on the next word."""

    def __init__(self):
        self.pieces = []

    def __call__(self, text):
        ids = []
        for piece in re.findall(r"\s?\S", text):
            if piece not in self.pieces:
                self.pieces.append(piece)
            ids.append(self.pieces.index(piece))
        return TokenizedText(mx.array(ids, dtype=mx.int32)[None, :])

    def decode(self, tokens):
        return "".join(self.pieces[token] for token in tokens).lstrip()


@pytest.mark.parametrize(
    "text",
    [
        "It costs 3.14 dollars today.",
        "We paid $822.95 for the new chairs.",
        "Read the guide at www.kyutai.org first.",
        "Write to jo@icloud.com before noon.",
        "Bring a tool, e.g. a hammer or a saw.",
        "We start at 4 p.m. on the first day.",
    ],
)
def test_split_keeps_periods_inside_numbers_and_words(text):
    assert split_into_best_sentences(CharTokenizer(), text) == [text]


def test_split_does_not_end_a_chunk_after_a_title():
    text = "We will meet the new doctor at noon, Dr. Miller from the clinic."
    assert split_into_best_sentences(CharTokenizer(), text) == [text]


def test_split_still_ends_sentences_at_periods():
    assert split_into_best_sentences(
        CharTokenizer(),
        "I counted to 3. 14 people were there. They all stayed until the end.",
    ) == ["I counted to 3. 14 people were there.", "They all stayed until the end."]


@pytest.mark.parametrize(
    "text",
    [
        "He said “Stop.” Then he left.",
        "He said 'Stop.' Then he left.",
        "(quietly.) Okay then.",
        "He said (“Stop.”) Then he left.",
        "He left. “Hi.” Bye.",
    ],
)
def test_split_keeps_closing_quotes_and_brackets_with_their_sentence(text):
    assert split_into_best_sentences(CharTokenizer(), text) == [text]


def test_closing_quote_does_not_start_the_next_chunk():
    assert split_into_best_sentences(
        CharTokenizer(),
        "“We should leave before the storm reaches the valley.” "
        "She looked at the dark clouds.",
    ) == [
        "“We should leave before the storm reaches the valley.”",
        "She looked at the dark clouds.",
    ]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("hello world", "Hello world."),
        ("it costs 42", "It costs 42."),
        ("hello world!", "Hello world!"),
        ("wait for it...", "Wait for it..."),
        ("hello world,", "Hello world."),
        ("hello world:", "Hello world."),
        ("hello world -", "Hello world."),
        ('he said "go home"', 'He said "go home".'),
        ("she whispered 'run'", "She whispered 'run'."),
        ('he said "go home."', 'He said "go home."'),
        ('he said "go home,"', 'He said "go home."'),
        ("is it (really)?", "Is it (really)?"),
        ("see the note (below)", "See the note (below)."),
        ("up by 50%", "Up by 50%."),
    ],
)
def test_prompt_ends_with_terminal_punctuation(text, expected):
    prompt, _ = prepare_text_prompt(text)
    assert prompt.strip() == expected


@pytest.mark.parametrize(
    "text, count, expected",
    [
        ("Hello!", 2, '"Hello"!'),
        ("Ready?", 3, '"Ready"?'),
        ("Come in.", 3, '" Come" in.'),
        ("Where to?", 3, '" Where" to?'),
        ("Good morning.", 4, None),
        ("A B C.", 3, None),
        ("I'm.", 3, None),
        ("OK.", 2, None),
        ("Café.", 2, None),
        ("42.", 2, None),
        ('"No!"', 3, None),
        ("Wait...", 3, None),
        ("Hello", 2, None),
    ],
)
def test_short_text_conditioning(config, text, count, expected):
    model = Model(config)
    conditioner = model.flow_lm.conditioner
    original = TokenizedText(mx.zeros((1, count), dtype=mx.int32))
    with patch.object(conditioner, "prepare", return_value=original) as prepare:
        # Models with an audio prefix keep their original tokens.
        assert model._prepare_text_tokens(text) is original
        prepare.assert_called_once_with(text)

        model.flow_lm.voice_name = object()
        prepare.reset_mock()
        revised = TokenizedText(mx.ones((1, 6), dtype=mx.int32))
        prepare.side_effect = [original, revised]
        actual = model._prepare_text_tokens(text)
        if expected is None:
            prepare.assert_called_once_with(text)
            assert actual is original
        else:
            assert [c.args for c in prepare.call_args_list] == [(text,), (expected,)]
            assert actual is revised


def test_short_sentence_keeps_original_frame_budget(config):
    model = Model(config)
    model.flow_lm.voice_name = object()
    with patch.object(
        pocket_tts, "split_into_best_sentences", return_value=["Hello world."]
    ):
        (sentence,) = model._sentences("hello world", None)
    expected = model.flow_lm.conditioner.prepare('" Hello" world.')
    assert mx.array_equal(sentence.prompt, expected.tokens).item()
    assert sentence.limit == 4 * model.mimi.frame_rate
    assert sentence.tail == 5


@pytest.mark.parametrize(
    "chunks, expected",
    [
        # A short first sentence must not give the long ones its longer tail.
        (["Hello world.", "Another test with many more words here."], [5, 3]),
        # A long first sentence must not cut the tail of a short one.
        (["Another test with many more words here.", "Hello world."], [3, 5]),
    ],
)
def test_frames_after_eos_is_guessed_per_chunk(config, chunks, expected):
    model = Model(config)
    seen = []

    def record(model_state, sentence):
        seen.append(sentence.tail)
        yield mx.zeros((1,))

    with (
        patch.object(pocket_tts, "split_into_best_sentences", return_value=chunks),
        patch.object(model, "_get_flow_cache_num_frames", return_value=0),
        patch.object(model, "_slice_flow_cache"),
        patch.object(model, "_decode_sentence", side_effect=record),
    ):
        list(model.generate_audio_stream({}, " ".join(chunks)))
        assert seen == expected

        seen.clear()
        list(model.generate_audio_stream({}, " ".join(chunks), frames_after_eos=7))
        assert seen == [7, 7]


def test_decode_rope_matches_reference_at_changing_positions():
    from mlx_audio.tts.models.pocket_tts.rope import RotaryEmbedding, apply_rope

    q, k = mx.random.normal((2, 1, 1, 4, 64))
    rotate = RotaryEmbedding()
    for pos in (0, 1, 31, 255, 512):
        actual = rotate(q, k, pos)
        expected = apply_rope(q, k, pos)
        for out, ref in zip(actual, expected):
            np.testing.assert_allclose(np.asarray(out), np.asarray(ref), atol=2e-4)


def test_streaming_decoder_preserves_window_and_reset(config):
    # The window ends within a block. Attention must retain all visible
    # keys for the first query and mask the expired ones for later queries.
    config["mimi"]["transformer_context"] = 7
    model = Model(config)
    mimi = model.mimi
    samples = [mx.random.normal((1, 8, 1)) for _ in range(10)]

    def decode():
        mimi.reset_state()
        y = mx.concatenate([mimi.decode_step(x) for x in samples], axis=-1)
        return np.asarray(y)

    actual = decode()
    for c in mimi.decoder_cache:
        assert c.offset == 40
        assert c.keys.shape[-2] == 7 - 1 + 4
    np.testing.assert_array_equal(decode(), actual)
    mimi.decoder_cache = mimi.decoder_transformer.make_cache()
    np.testing.assert_allclose(actual, decode(), atol=1e-5)


def test_grouped_streams_keep_independent_decoder_history(config):
    model = Model(config)
    sampling = model._sampling_params(temperature=0, eos_threshold=1e9)

    def stream(text):
        state = model.init_state()
        state["_sampling"] = sampling
        return model._decode_sentence(state, model._prepare_sentence(text, 0))

    expected = list(stream("Hello world."))
    first = stream("Hello world.")
    head = next(first)
    other = stream("Another test!")
    next(other)
    other.close()
    np.testing.assert_array_equal(
        mx.concatenate([head, *first]), mx.concatenate(expected)
    )


@pytest.mark.parametrize("tail", [0, 1, 3])
def test_stream_yields_correct_audio_tail(config, tail):
    model = Model(config)

    model.eos_threshold = -1e9
    state = model.init_state()
    chunks = list(
        model._decode_sentence(state, model._prepare_sentence("Hello world.", tail))
    )
    assert len(chunks) == tail
    assert all(c.size == 8 for c in chunks)


@pytest.mark.parametrize(("size", "expected"), [(8, [1] * 8), (7, [1, 7])])
def test_short_stream_groups_only_when_a_full_block_fits(config, size, expected):
    model = Model(config)
    model.eos_threshold = 1e9
    # At two frames per second, this prompt has seven frames left after the first.
    with (
        patch.object(pocket_tts, "_BLOCK_FRAMES", size),
        patch.object(model.mimi, "decode_step", wraps=model.mimi.decode_step) as decode,
    ):
        frames = list(
            model._decode_sentence(
                model.init_state(), model._prepare_sentence("Hello world.", 0)
            )
        )
    assert len(frames) == 8
    assert [call.args[0].shape[-1] for call in decode.call_args_list] == expected


def test_grouped_stream_keeps_rng_and_cache_at_consumer_position(config):
    model = Model(config)
    model.eos_threshold = -1e9
    text = "Hello world."
    n = model.flow_lm.conditioner.prepare(text).tokens.shape[-1]
    # Two frames per second with a four-second budget for this prompt.
    # A three-frame block puts a boundary immediately after frame four.
    with patch.object(pocket_tts, "_BLOCK_FRAMES", 3):
        for tail, cancel_at in [
            (0, None),
            (1, None),
            (3, None),
            (4, None),
            (6, None),
            (8, None),
            (10, None),
            (7, 2),
        ]:
            mx.random.seed(123)
            state = model.init_state()
            stream = model._decode_sentence(state, model._prepare_sentence(text, tail))
            if cancel_at:
                frames = [next(stream) for _ in range(cancel_at)]
                stream.close()
                consumed = cancel_at
            else:
                frames = list(stream)
                consumed = min(tail + 1, 8)
            assert len(frames) == (cancel_at or min(tail, 8))
            assert model._get_flow_cache_num_frames(state) == n + consumed
            observed = mx.random.state[0]
            mx.random.seed(123)
            for _ in range(1 + consumed):  # one prefill draw
                mx.random.normal((1, model.flow_lm.ldim))
            np.testing.assert_array_equal(
                np.asarray(observed), np.asarray(mx.random.state[0])
            )


@pytest.mark.parametrize("flow_type", ["lsd", "drifting"])
def test_grouped_multiple_sentences_match_single_frame_sampling(config, flow_type):
    config["flow_lm"]["flow_type"] = flow_type
    model = Model(config)
    model.eos_threshold = -1e9
    model.lsd_decode_steps = 2 if flow_type == "lsd" else 1
    model.noise_clamp = 1.2
    texts = ["Hello world.", "Another test."]

    def render(size):
        mx.random.seed(42)
        with (
            patch.object(pocket_tts, "_BLOCK_FRAMES", size),
            patch.object(pocket_tts, "split_into_best_sentences", return_value=texts),
        ):
            frames = list(
                model.generate_audio_stream(
                    model.init_state(), " ".join(texts), frames_after_eos=5
                )
            )
        assert len(frames) == 10
        return np.asarray(mx.concatenate(frames)), np.asarray(mx.random.state[0])

    ref, key = render(1)
    actual, new_key = render(3)
    np.testing.assert_array_equal(key, new_key)
    np.testing.assert_allclose(actual, ref, atol=5e-5, rtol=1e-4)


@pytest.mark.parametrize("lazy", [False, True])
def test_phonon_warmup_switches_only_between_requests(
    config, tmp_path, monkeypatch, lazy
):
    from threading import Event
    from types import SimpleNamespace

    from mlx_audio.tts.models.pocket_tts import phonon
    from mlx_audio.tts.utils import load

    # Exercise the real loader with a tiny checkpoint and a controllable job.
    model = Model(config)
    weights = upstream_weights(model, dict(tree_flatten(model.parameters())))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), weights)
    config["model_type"] = "pocket_tts"
    (tmp_path / "config.json").write_text(json.dumps(config))
    release = Event()
    pipeline = SimpleNamespace(
        count=28,
        voices=None,
        warmup=lambda: release.wait(timeout=10),
        prime=lambda: None,
    )
    monkeypatch.setattr(
        Model,
        "_can_accelerate",
        lambda self, sampling=None: sampling is None or sampling.noise_clamp is None,
    )
    monkeypatch.setattr(phonon, "_WARMUP_BUDGET", 0)
    monkeypatch.setattr(phonon.kernels, "compatible_keys", lambda count: True)
    monkeypatch.setattr(
        Model, "_load_audio_prompt", lambda self, prompt: mx.zeros((1, 0, 8))
    )
    paths = []

    def packets(self, model_state, **kwargs):
        for _ in range(2):
            paths.append(model_state.get("_pipeline"))
            yield mx.ones((8,))

    monkeypatch.setattr(Model, "generate_audio_stream", packets)
    with patch.object(phonon, "prepare", return_value=pipeline) as prepare:
        loaded = load(tmp_path, lazy=lazy, strict=True)
        assert prepare.call_count == int(not lazy)
        interrupted = loaded.generate(
            "Hello world.", stream=True, streaming_interval=0.1
        )
        next(interrupted)
        interrupted.close()
        assert loaded._phonon_warmup._idle.is_set()
        paths.clear()
        stream = loaded.generate("Hello world.", stream=True, streaming_interval=0.1)
        next(stream)
        assert not loaded._phonon_warmup._idle.is_set()
        release.set()
        assert loaded._phonon_warmup.wait(timeout=10) is pipeline
        list(stream)
        assert paths == [None, None]
        assert loaded._phonon_warmup._idle.is_set()
        list(loaded.generate("Hello world."))
        assert paths[-2:] == [pipeline, pipeline]
        list(loaded.generate("Hello world.", noise_clamp=1.0))
        assert paths[-2:] == [None, None]
        prepare.assert_called_once_with(loaded, pocket_tts._BLOCK_FRAMES)
        loaded.load_weights([], strict=False)
        assert loaded._phonon_warmup is None


@pytest.mark.parametrize("length", [0, 9, 1024, 1025])
def test_drifting_routes_only_supported_speaker_prefixes(config, tmp_path, length):
    from types import SimpleNamespace

    config["flow_lm"]["flow_type"] = "drifting"
    model = Model(config)
    prompt = tmp_path / "voice.safetensors"
    mx.save_safetensors(str(prompt), {"emb": mx.ones((1, length, 8))})
    pipeline = object()
    model._phonon_warmup = SimpleNamespace(pending=False, pipeline=pipeline)
    # Inspect the request state before sampling, without requiring Metal.
    with (
        patch.object(mx.metal, "is_available", return_value=True),
        patch.object(mx, "default_device", return_value=mx.gpu),
        patch.object(model, "generate_audio", return_value=mx.zeros((8,))) as generate,
    ):
        list(model.generate("Hello world.", voice=str(prompt)))
    state = generate.call_args.kwargs["model_state"]
    if length > 1024:
        assert "_pipeline" not in state and "_speaker_prefix" not in state
    else:
        assert state["_pipeline"] is pipeline
        assert "voice_embedding" not in state
        if length:
            prefix = state["_speaker_prefix"]
            assert len(prefix) == 1
            assert prefix[0][0].shape[2] == prefix[0][1].shape[2] == length
        else:
            assert "_speaker_prefix" not in state


def test_default_speaker_reuse_is_private_and_tracks_replacement(config, tmp_path):
    from mlx_audio.tts.models.pocket_tts.phonon import Pipeline

    config["flow_lm"]["flow_type"] = "drifting"
    model = Model(config)
    pipeline = object.__new__(Pipeline)
    pipeline._speaker = None
    path = tmp_path / "default-voice.safetensors"
    old = mx.random.normal((1, 9, 8), key=mx.random.key(53))
    mx.save_safetensors(str(path), {"emb": old})

    def request(prompt):
        source = model._load_speaker(prompt, pipeline)
        return model._request_state(source, pipeline)

    mx.random.seed(42)
    expected = model.get_state_for_audio_prompt(path)
    expected_rng = mx.random.state[0]
    mx.random.seed(42)
    before = mx.random.state[0]
    pipeline.prime_speaker(model)
    assert mx.random.state[0] is before
    with patch.object(model, "_load_audio_prompt", side_effect=AssertionError):
        batch_speaker = model._load_speaker(path, pipeline)
        assert mx.random.state[0] is before
        first = request(path)
        assert batch_speaker.prefix is first["_speaker_prefix"]
        np.testing.assert_array_equal(mx.random.state[0], expected_rng)
        # Growing a grouped request must not extend the next request.
        model.flow_lm.transformer(old, first["flow_cache"])
        second = request(path)
    assert first["flow_cache"][0].offset == 18
    assert second["flow_cache"][0].offset == 9
    for actual, ref in zip(second["flow_cache"], expected["flow_cache"]):
        for x, y in zip(actual.state, ref.state):
            np.testing.assert_array_equal(x, y)

    another = tmp_path / "voice.safetensors"
    mx.save_safetensors(str(another), {"emb": old[:, :4]})
    speaker = pipeline._speaker
    assert request(another)["flow_cache"][0].offset == 4
    assert pipeline._speaker is speaker
    another.replace(path)
    assert request(path)["flow_cache"][0].offset == 4
    assert pipeline._speaker is not speaker


def test_grouped_sampling_reuses_traces_across_request_values(config, monkeypatch):
    monkeypatch.setattr(pocket_tts, "_BLOCK_FRAMES", 3)
    model = Model(config)
    sample = model.flow_lm.sample_block
    traces = []

    def trace(*args):
        traces.append(args[-1])
        return sample(*args)

    monkeypatch.setattr(model.flow_lm, "sample_block", trace)
    sentence = model._prepare_sentence("Hello world.", 2)

    def render(temp, clamp, threshold):
        mx.random.seed(42)
        state = model.init_state()
        state["_sampling"] = model._sampling_params(
            temp, noise_clamp=clamp, eos_threshold=threshold
        )
        return list(model._decode_sentence(state, sentence))

    silent_noise = render(0, 1.0, 100)
    noisy = render(0.8, 2.0, 200)
    assert len(silent_noise) == len(noisy) == sentence.limit
    assert not mx.array_equal(
        mx.concatenate(silent_noise), mx.concatenate(noisy)
    ).item()
    assert len(render(0.5, 1.5, -100)) == 2
    # One trace each for the first frame and subsequent blocks.
    assert traces == [1, 3]


def test_pending_warmup_skips_temporary_graph_and_preserves_rng(config, monkeypatch):
    monkeypatch.setattr(pocket_tts, "_BLOCK_FRAMES", 3)
    model = Model(config)
    model.eos_threshold = -1e9

    def render(defer):
        mx.random.seed(42)
        state = model.init_state()
        state["_defer_compile"] = defer
        frames = list(
            model._decode_sentence(state, model._prepare_sentence("Hello world.", 4))
        )
        return np.asarray(mx.concatenate(frames)), np.asarray(mx.random.state[0])

    audio, key = render(True)
    assert model._compiled_block is None
    compiled, compiled_key = render(False)
    assert model._compiled_block is not None
    np.testing.assert_array_equal(key, compiled_key)
    np.testing.assert_allclose(audio, compiled, atol=5e-5, rtol=1e-4)


def test_batch_generate_validates_inputs_and_preserves_single_request(config):
    model = Model(config)
    assert list(model.batch_generate([])) == []
    with pytest.raises(TypeError, match="list"):
        list(model.batch_generate("Hello"))
    with pytest.raises(ValueError, match="length"):
        list(model.batch_generate(["Hello", "world"], voices=["Tilly"]))
    with pytest.raises(ValueError, match="length"):
        list(model.batch_generate(["Hello", "world"], ref_audios=[None]))
    with pytest.raises(ValueError, match="nonempty"):
        list(model.batch_generate(["Hello", " "]))
    for temp in (-1, [0.2], [0.8, -1], [float("inf"), 0], [0, float("nan")]):
        with pytest.raises(ValueError, match="temperature"):
            list(model.batch_generate(["Hello", "world"], temperature=temp))
    part = pocket_tts._build_generation_result(mx.ones(8), 16, 0, 0, 1)
    with patch.object(model, "_generate_request", return_value=[part]) as single:
        out = list(model.batch_generate(["Hello"], voices=["Tilly"], temperature=0))
        single.assert_called_once()
        req = single.call_args.args[0]
        assert req.voice == "Tilly" and req.sampling.temperature == 0
        assert out[0].audio is part.audio
        assert out[0].sequence_idx == 0 and out[0].is_final_chunk
        assert model._phonon_warmup is None


@pytest.mark.parametrize(
    "tokens,limit,tail,expected",
    [
        (256, 1024, 1024, True),
        (1, 1, 0, True),
        (257, 1, 0, False),
        (0, 1, 0, False),
        (1, 1025, 0, False),
        (1, 1, -1, False),
        (1, 1, 1025, False),
        (1, 1, 0.5, False),
    ],
)
def test_phonon_sentence_bounds(tokens, limit, tail, expected):
    sentence = pocket_tts._Sentence(mx.zeros((1, tokens), mx.int32), limit, tail)
    assert sentence.supported is expected


@pytest.mark.parametrize("lengths", [(5, 5), (3, 5), (5, 3), (3, 3)])
def test_speaker_fallback_loads_once_and_matches_serial(
    config, tmp_path, monkeypatch, lengths
):
    from types import SimpleNamespace

    monkeypatch.setattr(pocket_tts, "_MAX_PREFIX_FRAMES", 4)
    model = Model(config)
    monkeypatch.setattr(model, "_can_accelerate", lambda sampling=None: True)

    # Stand in for a supported row in a mixed batch.
    def generate(model, voice, tokens, limit, tail, sampling, prefix):
        yield mx.random.normal((8,))

    # If both prompts fit, simulate a failed warmup after both were read.
    pipeline = (
        SimpleNamespace(voices=None, generate=generate) if max(lengths) > 4 else None
    )
    model._phonon_warmup = SimpleNamespace(
        pending=False, pipeline=pipeline, wait=lambda: pipeline
    )
    texts = ["Hello world.", "Another test!"]
    voices = []
    for i, length in enumerate(lengths):
        path = tmp_path / f"voice-{i}.safetensors"
        mx.save_safetensors(str(path), {"emb": mx.random.normal((1, length, 8))})
        voices.append(str(path))

    mx.random.seed(123)
    expected = [next(model.generate(t, voice=v)).audio for t, v in zip(texts, voices)]
    key = mx.random.state[0]
    mx.random.seed(123)
    with patch.object(
        model, "_load_audio_prompt", wraps=model._load_audio_prompt
    ) as load:
        results = list(model.batch_generate(texts, voices=voices))
    assert load.call_count == len(voices)
    assert [r.sequence_idx for r in results] == [0, 1]
    for result, audio in zip(results, expected):
        np.testing.assert_array_equal(result.audio, audio)
    np.testing.assert_array_equal(mx.random.state[0], key)


@pytest.mark.parametrize("unsupported", ["sentence", "speaker"])
def test_batch_checks_bounds_before_compilation_or_speaker_prefill(
    config, monkeypatch, unsupported
):
    from mlx_audio.tts.models.pocket_tts import batch

    model = Model(config)
    monkeypatch.setattr(model, "_can_accelerate", lambda sampling=None: True)

    def unexpected(*args):
        pytest.fail("A rejected batch should not wait or prefill speaker caches")

    monkeypatch.setattr(model, "_ensure_phonon_warmup", unexpected)
    monkeypatch.setattr(model, "_prepare_speaker", unexpected)
    requests = batch._normalize_inputs(
        model, ["First", "Second"], None, None, [0.2, 0.6], {}
    )
    if unsupported == "sentence":
        monkeypatch.setattr(pocket_tts, "_MAX_PROMPT_TOKENS", 0)
    else:
        monkeypatch.setattr(pocket_tts, "_MAX_PREFIX_FRAMES", 4)
    key = mx.random.state[0]
    with patch.object(
        model, "_load_audio_prompt", side_effect=[mx.ones((1, n, 8)) for n in (3, 5)]
    ) as load:
        assert batch._prepare_batch(model, requests, None, False, {}) is None
        assert load.call_count == (0 if unsupported == "sentence" else 2)
        assert mx.random.state[0] is key


def test_batch_reuses_default_voice_loaded_before_warmup(config, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mlx_audio.tts.models.pocket_tts import batch

    model = Model(config)
    monkeypatch.setattr(model, "_can_accelerate", lambda sampling=None: True)
    path = tmp_path / "default-voice.safetensors"
    mx.save_safetensors(str(path), {"emb": mx.ones((1, 3, 8))})
    pipeline = SimpleNamespace(_speaker=None)
    model._phonon_warmup = SimpleNamespace(pipeline=None, wait=lambda: pipeline)
    requests = batch._normalize_inputs(model, ["First", "Second"], None, None, 0.7, {})
    key = mx.random.state[0]
    with patch.object(
        model, "_load_audio_prompt", wraps=model._load_audio_prompt
    ) as load:
        prepared, _, speakers = batch._prepare_batch(model, requests, None, False, {})
    assert prepared is pipeline
    load.assert_called_once_with(path)
    assert speakers[0] is speakers[1] is pipeline._speaker
    assert mx.random.state[0] is key


def test_single_and_batch_share_explicit_speaker_prefix(config, tmp_path, monkeypatch):
    from types import SimpleNamespace

    from mlx_audio.tts.models.pocket_tts import batch

    model = Model(config)
    monkeypatch.setattr(model, "_can_accelerate", lambda sampling=None: True)
    pipeline = SimpleNamespace(_speaker=None)
    model._phonon_warmup = SimpleNamespace(pending=False, pipeline=pipeline)
    path = tmp_path / "voice.safetensors"
    mx.save_safetensors(str(path), {"emb": mx.ones((1, 3, 8))})
    texts = ["First", "Second"]
    voices = [str(path)] * 2
    mx.random.seed(42)
    with patch.object(model, "generate_audio", return_value=mx.zeros((8,))) as generate:
        for text, voice in zip(texts, voices):
            list(model.generate(text, voice=voice))
    expected = mx.random.state[0]

    mx.random.seed(42)
    requests = batch._normalize_inputs(model, texts, voices, None, 0.7, {})
    prepared, _, speakers = batch._prepare_batch(model, requests, None, False, {})
    assert prepared is pipeline
    np.testing.assert_array_equal(mx.random.state[0], expected)
    assert pipeline._speaker is None
    for speaker, call in zip(speakers, generate.call_args_list, strict=True):
        prefix = call.kwargs["model_state"]["_speaker_prefix"]
        for pair, reference in zip(speaker.prefix, prefix, strict=True):
            for actual, ref in zip(pair, reference, strict=True):
                np.testing.assert_array_equal(actual, ref)


def test_batch_serial_fallback_keeps_input_indices(config):
    model = Model(config)
    part = pocket_tts._build_generation_result(mx.ones(8), 16, 0, 0, 1)
    with patch.object(model, "_generate_request", return_value=[part]) as single:
        out = list(
            model.batch_generate(
                ["Hello", "world"], temperature=[0, 0.8], noise_clamp=1.5
            )
        )
        requests = [call.args[0] for call in single.call_args_list]
        assert [req.sampling.temperature for req in requests] == [0, 0.8]
        assert [r.sequence_idx for r in out] == [0, 1]
        assert [req.text for req in requests] == ["Hello", "world"]
        assert all(req.sampling.noise_clamp == 1.5 for req in requests)


@pytest.mark.parametrize("temperature", [0.5, [0.1, 0.9]])
@pytest.mark.parametrize("stop", [0, 1, 2, 3])
def test_batch_streaming_keeps_individual_tails_and_indices(
    config, monkeypatch, stop, temperature
):
    from types import SimpleNamespace

    from mlx_audio.tts.models.pocket_tts import batch

    model = Model(config)
    monkeypatch.setattr(model, "_can_accelerate", lambda sampling=None: True)
    monkeypatch.setattr(
        model, "_phonon_warmup", SimpleNamespace(pipeline=None, wait=object)
    )
    monkeypatch.setattr(
        model, "_load_speaker", lambda *args, **kwargs: pocket_tts._Speaker(None)
    )
    monkeypatch.setattr(
        pocket_tts, "split_into_best_sentences", lambda tok, text: text.split("|")
    )

    def packets(model, pipeline, rows, sampling):
        temp = [p.temperature for p in sampling]
        if isinstance(temperature, list):
            assert temp == temperature[-len(rows) :]
        else:
            assert temp == [temperature] * len(rows)
        if len(rows) == 1:
            yield 0, mx.full((1, 1, 8), 4.0), [1]
            return
        yield 0, mx.stack([mx.ones((1, 8)), mx.full((1, 8), 2.0)]), [
            stop if stop == 0 else 5,
            4,
        ]
        yield 1, mx.stack([mx.ones((2, 8)), mx.full((2, 8), 2.0)]), [stop, 4]
        yield 3, mx.stack([mx.ones((1, 8)), mx.full((1, 8), 2.0)]), [stop, 4]

    monkeypatch.setattr(batch, "_packets", packets)
    for stream in (False, True):
        out = list(
            model.batch_generate(
                ["Hello", "Another|test"],
                stream=stream,
                streaming_interval=1,
                temperature=temperature,
            )
        )
        assert [r.sequence_idx for r in out if r.is_final_chunk] == [0, 1]
        for i, expected in enumerate(
            [mx.ones(stop * 8), mx.concatenate([mx.full(32, 2.0), mx.full(8, 4.0)])]
        ):
            parts = [r for r in out if r.sequence_idx == i]
            assert parts[-1].is_final_chunk
            assert all(p.is_streaming_chunk == stream for p in parts)
            np.testing.assert_array_equal(
                mx.concatenate([p.audio for p in parts]), expected
            )


def test_batch_prompt_bounds_padded_tokens_and_retains_row_order():
    from types import SimpleNamespace

    from mlx_audio.tts.models.pocket_tts import batch

    def prefill(x, capacity, prefix):
        size, width = x.shape
        assert size * width < 512
        return [x[:, 0]]

    pipeline = SimpleNamespace(conditioner=lambda t: t.tokens, prefill=prefill)
    rows = [
        (
            pocket_tts._Sentence(mx.full((1, 32 + i % 8), i), 120, 3),
            None,
            (),
        )
        for i in range(32)
    ]
    (ids,) = batch._prefill(pipeline, rows, 512)
    np.testing.assert_array_equal(ids, np.arange(32))


@pytest.mark.parametrize("model_type", [None, "gradium_phonon_tts", "pocket_tts"])
def test_generic_converter_routes_phonon_tts(config, tmp_path, model_type):
    from mlx_audio.convert import convert as convert_audio
    from mlx_audio.tts.utils import load

    source = tmp_path / "phonon-40m-en"
    source.mkdir()
    (tmp_path / "tokenizer.json").rename(source / "tokenizer.json")
    config["model_path"] = str(source)
    config["mimi"].update(encoder_enabled=False)
    if model_type:
        config["model_type"] = model_type
    model = Model(config)
    weights = dict(tree_flatten(model.parameters()))
    mx.save_safetensors(
        str(source / "model.safetensors"), upstream_weights(model, weights)
    )
    config.pop("model_path")
    (source / "config.json").write_text(json.dumps(config))

    dest = tmp_path / "converted"
    convert_audio(str(source), str(dest))
    saved = json.loads((dest / "config.json").read_text())
    assert saved["model_type"] == "pocket_tts"
    assert "model_path" not in saved
    loaded = load(dest, strict=True)
    restored = dict(tree_flatten(loaded.parameters()))
    assert restored.keys() == weights.keys()
    for name, value in weights.items():
        assert mx.array_equal(restored[name], value).item(), name
