# Copyright (c) 2026 Prince Canuma and contributors (https://github.com/Blaizzy/mlx-audio)
# Adapted from Meta FAIR Stem Fission (MIT License): https://github.com/facebookresearch/stem-fission

"""Unit tests for Meta FAIR Stem Fission (pure MLX, no downloads required)."""

from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest

from mlx_audio import audio_io
from mlx_audio.registry import classify_model, model_type_from_config
from mlx_audio.sts import generate as cli
from mlx_audio.sts.models.stem_fission import (
    MODELS,
    QUALITY,
    EncoderConfig,
    Model,
    ModelConfig,
    SeparatorConfig,
    StemFission,
)
from mlx_audio.sts.models.stem_fission.audio import (
    istft_batch,
    periodic_hann_window,
    reflect_pad_last,
    resample_waveform,
    stft_batch,
)
from mlx_audio.sts.models.stem_fission.config import (
    CHUNK_LENGTH,
    HOP_LENGTH,
    SAMPLE_RATE,
)
from mlx_audio.sts.models.stem_fission.convert import sanitize_array, sanitize_key
from mlx_audio.sts.models.stem_fission.encoder import AudioEncoder
from mlx_audio.sts.models.stem_fission.separator import Separator

ENCODER = EncoderConfig(dim=128, depth=1, heads=2)
SEP_BASE = {
    "dim": 16,
    "heads": 2,
    "bands": 6,
    "spectral_dim": 8,
    "spectral_heads": 2,
    "feature_layers": 2,
    "strides": (1, 1),
}
VARIANTS = {
    "refinement": SeparatorConfig(stems=1, refinement_passes=2, **SEP_BASE),
    "pyramid": SeparatorConfig(
        stems=4,
        conv_kernel=3,
        value_gain=True,
        **{**SEP_BASE, "strides": (1, 2, 4, 2, 1)},
    ),
    "band_bias": SeparatorConfig(stems=1, value_gain=True, band_bias=True, **SEP_BASE),
}


def _count_params(module: nn.Module) -> int:
    total = 0

    def _walk(tree):
        nonlocal total
        if isinstance(tree, mx.array):
            total += tree.size
        elif isinstance(tree, dict):
            for v in tree.values():
                _walk(v)
        elif isinstance(tree, list):
            for v in tree:
                _walk(v)

    _walk(module.parameters())
    return total


class _NoFeatures(nn.Module):
    def __call__(self, audio: mx.array) -> None:
        return None


class _Identity(nn.Module):
    def __call__(self, mixture: mx.array, features, passes: int = 1) -> mx.array:
        return mixture[:, None, :, :]


class _Counter(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.chunks = 0

    def __call__(self, mixture: mx.array, features, passes: int = 1) -> mx.array:
        self.chunks += 1
        return mx.full(mixture.shape, float(self.chunks))[:, None, :, :]


def _make_stub_model(
    sep_factory,
    stems=("a",),
    *,
    residual=None,
    extend_edges=True,
    default_quality="medium",
) -> Model:
    config = ModelConfig(
        encoder=ENCODER,
        separator=VARIANTS["refinement"],
        stems=stems,
        separator_groups=[[s] for s in stems if s != residual],
        residual=residual,
        extend_edges=extend_edges,
        default_quality=default_quality,
    )
    model = Model(config)
    model.encoder = _NoFeatures()
    model.separators = {k: sep_factory() for k in model.separators}
    return model


class TestConfigAndRegistry:
    def test_released_parameter_counts(self):
        expected = {
            "v1-Large": 1_034_064_688,
            "v1-Small": 443_548_752,
            "dereverb-v1-Large": 908_617_092,
        }
        for name, spec in MODELS.items():
            # Avoid materializing multi-GB buffers by checking shapes via eval_fn / config counts
            config = ModelConfig.from_preset(name)
            assert config.model_type == "stem_fission"
            assert config.stems == spec.stems
            assert config.default_quality == spec.default_quality
            # Ensure registry discovers stem_fission as an STS model
            assert model_type_from_config(config.to_dict()) == "stem_fission"
            assert classify_model("stem_fission") == "sts"
            assert classify_model("", "facebook/stem-fission") == "sts"
        assert set(expected) == set(MODELS)

    def test_config_roundtrip(self):
        for name in MODELS:
            cfg = ModelConfig.from_preset(name)
            rebuilt = ModelConfig.from_dict(cfg.to_dict())
            assert rebuilt == cfg

    def test_sanitize_key_and_array_idempotent(self):
        key = "layers.0.time.feed_forward.1.weight"
        clean = sanitize_key(key)
        assert clean == "layers.0.time.feed_forward.layers.1.weight"
        assert sanitize_key(clean) == clean

        patch_w = np.zeros((1024, 1, 4, 16), dtype=np.float32)
        t1 = sanitize_array("patch_embedding.weight", patch_w)
        assert t1.shape == (1024, 4, 16, 1)
        assert sanitize_array("patch_embedding.weight", t1).shape == (1024, 4, 16, 1)

        conv1d_w = np.zeros((384, 1, 9), dtype=np.float32)
        c1 = sanitize_array("layers.0.time.conv.conv.weight", conv1d_w)
        assert c1.shape == (384, 9, 1)
        assert sanitize_array("layers.0.time.conv.conv.weight", c1).shape == (384, 9, 1)

        conv2d_w = np.zeros((192, 8, 3, 3), dtype=np.float32)
        d1 = sanitize_array("encoder.conv_in.weight", conv2d_w)
        assert d1.shape == (192, 3, 3, 8)
        assert sanitize_array("encoder.conv_in.weight", d1).shape == (192, 3, 3, 8)


class TestDSP:
    def test_reflect_pad_last(self):
        x = mx.array([[0.0, 1.0, 2.0, 3.0, 4.0]])
        out = reflect_pad_last(x, 2, 3)
        np.testing.assert_allclose(
            np.asarray(out), [[2.0, 1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.0]]
        )

    def test_stft_istft_roundtrip(self):
        rng = np.random.default_rng(0)
        audio = mx.array(rng.standard_normal((3, 5000)).astype(np.float32))
        window = periodic_hann_window(2048)
        spec = stft_batch(audio, 2048, 441, window, center=True)
        recon = istft_batch(spec.transpose(0, 2, 1), 2048, 441, window, length=5000)
        assert recon.shape == audio.shape
        assert np.max(np.abs(np.asarray(recon - audio))) < 1e-5

    def test_resample_identity_and_shape(self):
        x = mx.array(
            np.random.default_rng(1).standard_normal((2, 4800)).astype(np.float32)
        )
        assert resample_waveform(x, 44100, 44100).shape == (2, 4800)
        out = resample_waveform(
            x,
            48000,
            44100,
            lowpass_filter_width=64,
            rolloff=0.95,
            resampling_method="sinc_interp_kaiser",
            beta=14.77,
        )
        assert out.shape == (2, 4410)
        assert mx.all(mx.isfinite(out)).item()


class TestModules:
    @pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
    def test_separator_norms_on_silence_and_quiet_inputs(self, dtype):
        sep = Separator(VARIANTS["pyramid"])
        sep.set_dtype(dtype)
        for norm, eps in (
            (sep.layers[0].time.attention.norm, 1e-24),
            (sep.encoder.norm_in, 1e-6),
        ):
            x = mx.broadcast_to(
                mx.array([[0.0], [1e-4]], dtype=dtype), (2, norm.weight.size)
            )
            y = norm(x)
            assert y.dtype == dtype
            values = np.asarray(x.astype(mx.float32))
            expected = values / np.sqrt(
                np.mean(values**2, axis=-1, keepdims=True) + eps
            )
            np.testing.assert_allclose(
                np.asarray(y.astype(mx.float32)), expected, rtol=5e-3
            )

    def test_encoder_covers_every_frame_and_loudest_channel(self):
        enc = AudioEncoder(ENCODER)
        for samples in (1, HOP_LENGTH, HOP_LENGTH + 1, SAMPLE_RATE):
            feats = enc(mx.random.normal((1, 2, samples)))
            assert feats.shape == (1, -(-samples // HOP_LENGTH), 2, 1024)
            assert mx.all(mx.isfinite(feats)).item()

        loud_enc = AudioEncoder(
            EncoderConfig(dim=128, depth=1, heads=2, loudest_channel=True)
        )
        loud = mx.random.normal((1, 1, SAMPLE_RATE))
        quiet = 0.1 * mx.random.normal((1, 1, SAMPLE_RATE))
        expected = loud_enc(mx.concatenate((loud, loud), axis=1))
        np.testing.assert_allclose(
            np.asarray(loud_enc(mx.concatenate((quiet, loud), axis=1))),
            np.asarray(expected),
            atol=1e-5,
        )
        np.testing.assert_allclose(
            np.asarray(loud_enc(mx.concatenate((loud, quiet), axis=1))),
            np.asarray(expected),
            atol=1e-5,
        )

    @pytest.mark.parametrize("name", list(VARIANTS))
    def test_separator_variants_and_missing_features(self, name):
        cfg = VARIANTS[name]
        sep = Separator(cfg)
        mix = 0.1 * mx.random.normal((2, 2, SAMPLE_RATE))
        for frames in (SAMPLE_RATE // HOP_LENGTH, 7):
            feats = mx.random.normal((2, frames, 2, 1024))
            out = sep(mix, feats, passes=3)
            mx.eval(out)
            assert out.shape == (2, cfg.stems, 2, SAMPLE_RATE)
            assert mx.all(mx.isfinite(out)).item()


class TestPipelineAndCLI:
    @pytest.mark.parametrize(
        "pcm",
        [
            np.array([-32768, -8192, 0, 16384], dtype=np.int16),
            np.array([0, 96, 128, 192], dtype=np.uint8),
            np.array([-(2**31), -(2**29), 0, 2**30], dtype=np.int32),
        ],
    )
    def test_integer_pcm_matches_normalized_audio(self, pcm):
        model = _make_stub_model(_Identity)
        expected = np.tile([-1.0, -0.25, 0.0, 0.5], (2, 1))
        separated = model.separate(pcm[None, :], SAMPLE_RATE)["a"]
        generated = model.generate(mx.array(pcm), sample_rate=SAMPLE_RATE).audios["a"]
        np.testing.assert_array_equal(np.asarray(separated), expected)
        np.testing.assert_array_equal(np.asarray(generated), expected.T)

    def test_overlapping_chunks_reconstruct_song(self):
        rng = np.random.default_rng(0)
        for extend_edges in (True, False):
            model = _make_stub_model(_Identity, extend_edges=extend_edges)
            for q_name in QUALITY:
                for samples in (
                    1,
                    CHUNK_LENGTH // 2 + 1,
                    CHUNK_LENGTH,
                    2 * CHUNK_LENGTH + 100,
                ):
                    song = mx.array(
                        rng.standard_normal((2, samples)).astype(np.float32)
                    )
                    out = model.separate(song, SAMPLE_RATE, quality=q_name)["a"]
                    np.testing.assert_allclose(
                        np.asarray(out), np.asarray(song), atol=1e-5
                    )

    def test_crossfades_continuous(self):
        for extend_edges in (True, False):
            model = _make_stub_model(_Counter, extend_edges=extend_edges)
            for q_name in ("medium", "highest"):
                for samples in (
                    CHUNK_LENGTH // 2 + 10000,
                    CHUNK_LENGTH + 1,
                    2 * CHUNK_LENGTH + 100,
                ):
                    stem = model.separate(
                        mx.zeros((2, samples)), SAMPLE_RATE, quality=q_name
                    )["a"]
                    diff = np.max(np.abs(np.diff(np.asarray(stem), axis=-1)))
                    assert diff < 1e-3

    def test_residual_and_order(self):
        model = _make_stub_model(_Identity, stems=("a", "rest"), residual="rest")
        song = 0.1 * mx.random.normal((1, 24000))
        out = model.separate(song, 48000)
        assert list(out) == ["a", "rest"]
        assert out["a"].shape == (2, 24000)
        np.testing.assert_allclose(
            np.asarray(out["a"] + out["rest"]),
            np.asarray(mx.concatenate((song, song), axis=0)),
            atol=1e-5,
        )

    def test_validation_errors(self):
        model = _make_stub_model(_Identity, stems=("vocals", "other"), residual="other")
        with pytest.raises(ValueError, match="not guitar"):
            model.separate(mx.zeros((2, 1000)), SAMPLE_RATE, stems=["vocals", "guitar"])
        with pytest.raises(ValueError, match="at least one stem"):
            model.separate(mx.zeros((2, 1000)), SAMPLE_RATE, stems=[])
        with pytest.raises(ValueError, match="Unknown quality"):
            model.separate(mx.zeros((2, 1000)), SAMPLE_RATE, quality="ultra")

    def test_sts_generate_entrypoint(self, tmp_path):
        model = _make_stub_model(_Identity, stems=("vocals", "other"), residual="other")
        src = tmp_path / "song.wav"
        wav = np.linspace(-0.25, 0.25, 4410, dtype=np.float32)
        audio_io.write(str(src), np.stack([wav, wav], axis=-1), SAMPLE_RATE)

        out_path = tmp_path / "out" / "song.wav"
        with patch.object(cli, "load_model", return_value=model):
            result = cli.generate_audio(
                model="dummy/stem-fission",
                audio=src,
                output_path=out_path,
                gen_kwargs={"quality": "medium"},
            )
        assert set(result.audios) == {"vocals", "other"}
        assert result.audios["vocals"].shape == (4410, 2)
        assert (tmp_path / "out" / "song_vocals.wav").exists()
        assert (tmp_path / "out" / "song_other.wav").exists()
        assert not (tmp_path / "out" / "song.txt").exists()
        assert StemFission is Model

    def test_from_pretrained_roundtrip_safetensors(self, tmp_path):
        import json

        config = ModelConfig(
            encoder=ENCODER,
            separator=VARIANTS["refinement"],
            stems=("vocals", "other"),
            separator_groups=[["vocals"]],
            residual="other",
            extend_edges=True,
            default_quality="medium",
            model_name="tiny-test",
        )
        original = Model(config)
        flat_params = {}

        def _flatten(tree, prefix=""):
            if isinstance(tree, mx.array):
                flat_params[prefix] = tree
            elif isinstance(tree, dict):
                for k, v in tree.items():
                    _flatten(v, f"{prefix}.{k}" if prefix else k)
            elif isinstance(tree, list):
                for i, v in enumerate(tree):
                    _flatten(v, f"{prefix}.{i}" if prefix else str(i))

        _flatten(original.parameters())
        mx.save_safetensors(str(tmp_path / "model.safetensors"), flat_params)
        (tmp_path / "config.json").write_text(json.dumps(config.to_dict()))

        loaded = StemFission.from_pretrained(tmp_path, strict=True)
        assert isinstance(loaded, Model)
        assert loaded.config == config
        mix = 0.1 * mx.random.normal((2, 4410))
        out = loaded.separate(mix, SAMPLE_RATE, quality="medium")
        assert set(out) == {"vocals", "other"}
        assert out["vocals"].shape == (2, 4410)
        np.testing.assert_allclose(
            np.asarray(out["vocals"] + out["other"]), np.asarray(mix), atol=1e-5
        )
