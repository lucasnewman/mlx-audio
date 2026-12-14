"""MT-Sidon regression tests with local tensors and checkpoints."""

import json
from dataclasses import asdict

import mlx.core as mx
import numpy as np
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mlx_audio.registry import classify_model, model_type_from_config
from mlx_audio.sts import MTSidon, MTSidonConfig, load
from mlx_audio.sts.models.dialogue_sidon.config import EncoderConfig
from mlx_audio.sts.models.dialogue_sidon.encoder import Encoder
from mlx_audio.sts.models.mt_sidon import model as mt
from mlx_audio.sts.models.mt_sidon.activity import select_activity


@pytest.fixture
def model():
    encoder = EncoderConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        conv_depthwise_kernel_size=3,
        left_max_position_embeddings=4,
        right_max_position_embeddings=2,
    )
    return MTSidon(
        MTSidonConfig(
            encoder=encoder,
            vae_encoder=encoder,
            readout_dim=20,
            latent_dim=4,
            bottleneck_dim=8,
            decoder_channels=16,
        )
    )


def test_source_loader_and_folded_decoder(model, tmp_path, monkeypatch):
    from mlx_audio.codec.models.descript.dac import Decoder
    from mlx_audio.convert import Domain, detect_model_domain
    from mlx_audio.sts.models.mt_sidon.conversion import prepare_config

    cfg = model.config
    config = {
        "format": "mtsidon",
        "version": 1,
        "cfg": {
            "conditioner": {"hf_config": asdict(cfg.encoder)},
            "readout": {"hidden": cfg.readout_dim},
            "kernels": {"max_speakers": 4},
            "vae": {
                "hf_config": asdict(cfg.vae_encoder),
                "hidden_dim": cfg.bottleneck_dim,
                "latent_dim": cfg.latent_dim,
                "decoder_channels": cfg.decoder_channels,
                "decoder_rates": cfg.decoder_rates,
            },
        },
    }
    assert classify_model(model_type_from_config(config)) == "sts"
    assert classify_model("", "sarulab-speech/MT-Sidon") == "sts"
    assert detect_model_domain(config, tmp_path) == Domain.STS
    assert prepare_config(config, tmp_path) == asdict(cfg)
    source = {}

    def pack_encoder(encoder, root):
        for key, v in tree_flatten(encoder.parameters()):
            name = "encoder." + key if key.startswith("layers.") else key
            source[root + name] = v.transpose(0, 2, 1) if v.ndim == 3 else v

    pack_encoder(model.encoder, "conditioner.")
    pack_encoder(Encoder(cfg.vae_encoder), "vae.ssl_model.")
    for key, v in tree_flatten(model.parameters()):
        if key.startswith(("kernels.", "readout.")):
            if key.startswith("kernels."):
                key = key.replace(".layers.2.", ".layers.3.")
            source[key.replace(".layers.", ".")] = v
    for idx, linear in [(0, nn.Linear(16, 8)), (2, nn.Linear(8, 8))]:
        for key, v in tree_flatten(linear.parameters()):
            source[f"vae.bottleneck.encoder.{idx}.{key}"] = v
    decoder = Decoder(cfg.latent_dim, cfg.decoder_channels, cfg.decoder_rates)
    for key, v in tree_flatten(decoder.parameters()):
        key = key.replace(".layers.", ".")
        if v.ndim == 3:
            # Transposed convolutions are block.1 immediately inside a decoder stage.
            upsample = len(key.split(".")) == 5 and ".block.1." in key
            v = v.transpose(2, 0, 1) if upsample else v.transpose(0, 2, 1)
        source["vae.decoder." + key] = v
    source.update(
        {
            "vae.mean": mx.ones((4,)),
            "vae.var": mx.full((4,), 2.0),
            "vae.stats_ready": mx.array(True),
        }
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), source)
    loaded = load(tmp_path, strict=True)
    assert loaded._diarizer is None
    for key, value in tree_flatten(model.parameters()):
        if key.startswith(("encoder.", "readout.", "kernels.")):
            np.testing.assert_array_equal(
                value, dict(tree_flatten(loaded.parameters()))[key]
            )
    monkeypatch.setattr(mt, "DECODE_FRAMES", 7)
    latent = mx.random.normal((1, 40, 4), key=mx.random.key(5))
    # Compare the kernel folding and chunk boundaries in full precision,
    # independent of the GPU's TF32 dispatch for different sequence lengths.
    with mx.stream(mx.cpu):
        expected = decoder(latent * mx.sqrt(mx.array(2.00001)) + 1)[0, :, 0]
        actual = loaded._decode(latent[0], 40 * mt.HOP)
    np.testing.assert_allclose(actual[: expected.size], expected, atol=3e-5)
    assert actual.size == 40 * mt.HOP
    assert mx.all(actual[expected.size :] == 0)
    assert mx.all(mx.isfinite(loaded.silence_latent))

    # A converted checkpoint can live in a directory with an arbitrary name.
    (tmp_path / "config.json").write_text(json.dumps(asdict(cfg)))
    mx.save_safetensors(
        str(tmp_path / "model.safetensors"), dict(tree_flatten(loaded.parameters()))
    )
    reloaded = load(tmp_path, strict=True)
    with mx.stream(mx.cpu):
        np.testing.assert_array_equal(reloaded._decode(latent[0], 40 * mt.HOP), actual)


def test_activity_selection_and_unselected_background():
    probs = np.zeros((127, 4), dtype=np.float32)
    probs[6:, 0] = 0.7
    probs[:110, 1] = 0.9
    probs[:100, 2] = 1  # exactly 1 s, excluded after scoring
    probs[126, 3] = 1  # unpaired last 10 ms frame is dropped
    channels, target, background = select_activity(probs, 70, None, 4, fallback=True)
    assert channels == [1, 0]
    assert target.shape == (2, 70)
    assert background[0, 0] == 1
    np.testing.assert_array_equal(target[:, -1], target[:, 62])
    assert select_activity(probs, 50, 1, 4, fallback=True)[0] == [2]

    quiet = np.array([[0.1, 0.4]], dtype=np.float32)
    assert select_activity(quiet, 4, None, 4, fallback=True)[0] == [1]
    assert select_activity(quiet, 4, None, 4, fallback=False)[0] == []


def test_generate_sample_rate_length_and_arrival_order(model, monkeypatch):
    inputs = []

    def probs(wave16, streaming):
        inputs.append((wave16.shape, streaming))
        result = np.zeros((8, 8), dtype=np.float32)
        result[:4, 3] = 0.8
        result[4:, 1] = 1
        return result

    monkeypatch.setattr(model, "_probabilities", probs)
    audio = np.random.default_rng(1).normal(size=(815, 2)).astype(np.float32)
    result = model.generate(audio, 16000, speakers=2)
    assert inputs == [((816,), False)]
    assert result.sample_rate == 24000
    assert list(result.audios) == ["speaker_1", "speaker_2"]
    a, b = result.audios.values()
    assert a.shape == b.shape == (1223,)
    assert mx.all(mx.isfinite(a)) and not mx.array_equal(a, b)
    assert mx.array_equal(
        model.separate(audio.mean(-1), 16000, speakers=2).speakers, mx.stack([a, b])
    )


def test_long_recording_joins_channels_and_fills_absent_windows(model, monkeypatch):
    monkeypatch.setattr(mt, "WINDOW_FRAMES", 4)
    model.silence_latent = mx.full((4,), -1.0)
    # Starts 0, 4, 6. The shared channel switches at the middle of the
    # final overlap. A channel detected on just one side keeps its full span.
    windows = iter([{2: 2}, {0: 4, 1: 1}, {0: 6, 2: 8}])

    def latents(*args):
        return {
            k: mx.full((4, 4), v, dtype=mx.float32) for k, v in next(windows).items()
        }

    monkeypatch.setattr(model, "_window", latents)
    monkeypatch.setattr(model, "_decode", lambda z, samples: z[:, 0])
    probs = np.zeros((20, 3), dtype=np.float32)
    probs[0, 2] = probs[8, 1] = probs[10, 0] = 1
    tracks = model._long_recording(mx.ones((10 * mt.HOP,)), probs)
    np.testing.assert_array_equal(
        mx.stack(tracks),
        [
            [2, 2, 2, 2, -1, -1, 8, 8, 8, 8],
            [-1, -1, -1, -1, 1, 1, 1, 1, -1, -1],
            [-1, -1, -1, -1, 4, 4, 4, 6, 6, 6],
        ],
    )


def test_long_input_with_no_speech(model, monkeypatch):
    monkeypatch.setattr(mt, "MAX_FRAMES", 5)
    monkeypatch.setattr(mt, "WINDOW_FRAMES", 4)

    def probabilities(wave, streaming):
        assert streaming
        return np.zeros((20, 8), dtype=np.float32)

    monkeypatch.setattr(model, "_probabilities", probabilities)
    audio = mx.zeros((7 * mt.HOP + 42,))
    assert model.separate(audio, 24000).speakers.shape == (0, 7 * mt.HOP)
    with pytest.raises(ValueError, match="known speaker count"):
        model.separate(audio, 24000, speakers=1)
    with pytest.raises(ValueError, match="between 1 and 8"):
        model.separate(audio, 24000, speakers=9)


def test_long_relative_attention_uses_global_positions_across_tiles():
    from mlx_audio.sts.models.dialogue_sidon.encoder import RelativeAttention

    cfg = EncoderConfig(
        hidden_size=8,
        num_attention_heads=1,
        left_max_position_embeddings=4,
        right_max_position_embeddings=2,
    )
    attn = RelativeAttention(cfg)
    x = mx.random.normal((1, 2051, 8), key=mx.random.key(12))
    mask = mx.arange(x.shape[1])[None, :] < 2015
    at = mx.array([0, 511, 512, 1024, 2048, 2050])
    q, k, v = attn.linear_q(x[:, at]), attn.linear_k(x), attn.linear_v(x)
    relative = mx.clip(mx.arange(x.shape[1])[None, :] - at[:, None], -4, 2) + 4
    bias = (q[:, :, None, :] * attn.distance_embedding(relative)).sum(axis=-1)
    logits = (q @ k.swapaxes(-1, -2) + bias) * (8**-0.5)
    expected = attn.linear_out(
        mx.softmax(mx.where(mask[:, None], logits, -mx.inf), axis=-1) @ v
    )
    np.testing.assert_allclose(attn(x, mask)[:, at], expected, atol=2e-4)
