import unittest

import mlx.core as mx
import numpy as np

from mlx_audio.tts.models.longcat_audiodit.config import (
    ModelConfig,
    TextEncoderConfig,
    VaeConfig,
)
from mlx_audio.tts.models.longcat_audiodit.longcat_audiodit import Model


class _RecordingIdentityVae:
    """Deterministic VAE decoder where frame t decodes to constant value latent[0, t, 0]."""

    def __init__(self, ratio: int):
        self.ratio = ratio
        self.call_lengths = []

    def decode(self, latent: mx.array) -> mx.array:
        self.call_lengths.append(int(latent.shape[1]))
        frame_vals = latent[:, :, :1]
        audio = mx.repeat(frame_vals, self.ratio, axis=1)
        return audio


def _make_tiny_model():
    vae_cfg = VaeConfig(
        in_channels=1,
        channels=4,
        c_mults=[1, 2],
        strides=[2, 4],
        latent_dim=4,
        encoder_latent_dim=8,
        use_snake=True,
        downsample_shortcut="averaging",
        upsample_shortcut="duplicating",
        out_shortcut="averaging",
        in_shortcut="duplicating",
        final_tanh=False,
        downsampling_ratio=8,
        sample_rate=24000,
        scale=0.71,
    )
    cfg = ModelConfig(
        dit_dim=16,
        dit_depth=2,
        dit_heads=2,
        dit_ff_mult=2.0,
        dit_text_dim=8,
        dit_dropout=0.0,
        dit_bias=True,
        dit_cross_attn=True,
        dit_adaln_type="global",
        dit_adaln_use_text_cond=True,
        dit_long_skip=True,
        dit_text_conv=True,
        dit_qk_norm=True,
        dit_cross_attn_norm=False,
        dit_eps=1e-6,
        dit_use_latent_condition=True,
        repa_dit_layer=1,
        latent_dim=4,
        sigma=0.0,
        sampling_rate=24000,
        latent_hop=8,
        max_wav_duration=2.0,
        text_encoder_model="google/umt5-base",
        text_add_embed=True,
        text_norm_feat=True,
        vae_config=vae_cfg,
        text_encoder_config=TextEncoderConfig(
            vocab_size=32,
            d_model=8,
            d_kv=4,
            d_ff=16,
            num_layers=1,
            num_heads=2,
            relative_attention_num_buckets=8,
            relative_attention_max_distance=16,
        ),
    )
    return Model(cfg)


class TestLongCatAudioDiTStreamDecode(unittest.TestCase):
    def test_stream_decode_short_chunks_preserve_length_and_alignment(self):
        model = _make_tiny_model()
        ratio = model.config.vae_config.downsampling_ratio
        sr = model.config.sampling_rate
        model.vae = _RecordingIdentityVae(ratio)

        # With sr=24000 and ratio=8, 0.004s = 12 frames.
        cases = [
            ("chunk_equals_overlap", 0.004, 0.004),  # 12 vs 12 (like 0.5s / 0.5s)
            ("chunk_shorter_than_overlap", 0.002, 0.004),  # 6 vs 12
            (
                "chunk_between_1x_and_2x_overlap",
                0.005,
                0.004,
            ),  # 15 vs 12 (like 0.75s / 0.5s)
            ("chunk_equals_2x_overlap", 0.008, 0.004),  # 24 vs 12
            ("single_frame_chunk", 0.0001, 0.004),  # 1 vs 12
            ("zero_overlap", 0.004, 0.0),  # 12 vs 0
            ("working_neighbor", 0.008, 0.002),  # 24 vs 6
        ]

        for name, chunk_seconds, overlap_seconds in cases:
            for total_frames in (1, 5, 12, 13, 19, 25, 37):
                with self.subTest(
                    case=name,
                    chunk_seconds=chunk_seconds,
                    overlap_seconds=overlap_seconds,
                    total_frames=total_frames,
                ):
                    ramp = mx.arange(1, total_frames + 1, dtype=mx.float32)
                    latent = mx.broadcast_to(
                        ramp[None, :, None], (1, total_frames, model.config.latent_dim)
                    )
                    results = list(
                        model._stream_decode(
                            latent,
                            sr,
                            0.0,
                            chunk_seconds=chunk_seconds,
                            overlap_seconds=overlap_seconds,
                        )
                    )
                    self.assertGreater(len(results), 0)
                    self.assertTrue(all(r.samples > 0 for r in results))
                    self.assertEqual(
                        [r.is_final_chunk for r in results],
                        [False] * (len(results) - 1) + [True],
                    )
                    combined = np.concatenate([np.array(r.audio) for r in results])
                    expected = np.repeat(
                        np.arange(1, total_frames + 1, dtype=np.float32), ratio
                    )
                    self.assertEqual(combined.shape, expected.shape)
                    np.testing.assert_allclose(combined, expected, atol=1e-5)

    def test_stream_decode_real_vae_short_chunk_length(self):
        mx.random.seed(0)
        model = _make_tiny_model()
        ratio = model.config.vae_config.downsampling_ratio
        sr = model.config.sampling_rate

        for chunk_seconds, overlap_seconds in ((0.004, 0.004), (0.005, 0.004)):
            for total_frames in (1, 10, 15, 25):
                with self.subTest(
                    chunk_seconds=chunk_seconds,
                    overlap_seconds=overlap_seconds,
                    total_frames=total_frames,
                ):
                    latent = mx.random.normal(
                        (1, total_frames, model.config.latent_dim)
                    )
                    results = list(
                        model._stream_decode(
                            latent,
                            sr,
                            0.0,
                            chunk_seconds=chunk_seconds,
                            overlap_seconds=overlap_seconds,
                        )
                    )
                    self.assertEqual(
                        sum(r.samples for r in results), total_frames * ratio
                    )
                    self.assertTrue(
                        all(np.isfinite(np.array(r.audio)).all() for r in results)
                    )

    def test_stream_decode_preserves_decoder_context_when_capping_overlap(self):
        model = _make_tiny_model()
        ratio = model.config.vae_config.downsampling_ratio
        sr = model.config.sampling_rate
        vae = _RecordingIdentityVae(ratio)
        model.vae = vae

        # chunk_frames = 12, requested overlap = 12 -> capped overlap = 6, hop = 6
        # Chunk 0 covers [0, 12) with right context 12 -> 24 frames decoded.
        latent = mx.ones((1, 40, model.config.latent_dim), dtype=mx.float32)
        list(
            model._stream_decode(
                latent, sr, 0.0, chunk_seconds=0.004, overlap_seconds=0.004
            )
        )
        self.assertEqual(vae.call_lengths[0], 24)


if __name__ == "__main__":
    unittest.main()
