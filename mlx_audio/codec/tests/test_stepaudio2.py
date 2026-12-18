import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import mlx.core as mx
import numpy as np

from mlx_audio.audio_io import write
from mlx_audio.codec.models.stepaudio2 import DiT, StepAudio2Token2Wav
from mlx_audio.utils import load_audio


class TestStepAudio2Codec(unittest.TestCase):
    def test_tiny_dit_forward_shape(self):
        model = DiT(
            in_channels=8,
            out_channels=2,
            mlp_ratio=2.0,
            depth=1,
            num_heads=2,
            head_dim=2,
            hidden_size=4,
        )
        x = mx.zeros((1, 2, 3))
        mu = mx.zeros((1, 2, 3))
        spks = mx.zeros((1, 2))
        cond = mx.zeros((1, 2, 3))
        t = mx.array([0.5])
        mask = mx.ones((1, 1, 3), dtype=mx.bool_)
        out = model(x, mask, mu, t, spks, cond)
        self.assertEqual(out.shape, (1, 2, 3))


class TestToken2WavPromptAudio(unittest.TestCase):
    def test_array_prompts_match_wav_at_both_feature_rates(self):
        tokenizer = Mock()
        tokenizer.quantize.return_value = (mx.zeros((1, 26)), mx.array([26]))
        speaker = Mock()
        speaker.inference.side_effect = lambda audio: audio[None]
        model = StepAudio2Token2Wav(
            flow=Mock(up_rate=2),
            hift=Mock(),
            speech_tokenizer=tokenizer,
            speaker_encoder=speaker,
        )
        model.decode = lambda tokens, prompt, **kwargs: prompt

        with TemporaryDirectory() as directory:
            for rate in (24000, 16000, 44100):
                path = Path(directory) / f"prompt-{rate}.wav"
                write(path, np.random.default_rng(0).uniform(-0.5, 0.5, rate), rate)
                waveform = load_audio(str(path), sample_rate=rate)
                expected = model([1], path)
                expected_mels = tokenizer.quantize.call_args.args[0]
                kwargs = {} if rate == 24000 else {"prompt_sample_rate": rate}
                for samples in (waveform, np.asarray(waveform)):
                    with self.subTest(rate=rate, kind=type(samples)):
                        prompt = model([1], samples, **kwargs)
                        self.assertEqual(prompt["embedding"].shape, (1, 16000))
                        self.assertEqual(prompt["prompt_feat_len"].item(), 50)
                        np.testing.assert_allclose(
                            tokenizer.quantize.call_args.args[0],
                            expected_mels,
                            atol=1e-5,
                        )
                        for key in ("embedding", "prompt_feat"):
                            np.testing.assert_allclose(
                                prompt[key], expected[key], atol=1e-5
                            )

    def test_invalid_array_sample_rate(self):
        model = StepAudio2Token2Wav(flow=Mock(), hift=Mock())
        for rate in (0, -1):
            with self.assertRaisesRegex(ValueError, "prompt_sample_rate"):
                model.prepare_prompt(mx.zeros(24000), prompt_sample_rate=rate)


class TestToken2WavPromptCache(unittest.TestCase):
    def setUp(self):
        self.model = StepAudio2Token2Wav(flow=Mock(), hift=Mock())
        self.model.prepare_prompt = Mock(
            side_effect=lambda wav, **kw: {"wav": wav, **kw}
        )
        self.model.decode = lambda tokens, prompt, **kw: prompt

    def test_same_path_reuses_prompt(self):
        alice = self.model([1], "alice.wav")
        self.assertIs(self.model([2], "alice.wav"), alice)
        self.assertIs(self.model([3], Path("alice.wav")), alice)
        self.model.prepare_prompt.assert_called_once()

    def test_different_path_rebuilds_prompt(self):
        self.model([1], "alice.wav")
        bob = self.model([2], "bob.wav")
        self.assertEqual(bob["wav"], "bob.wav")
        self.assertEqual(self.model.prepare_prompt.call_count, 2)

    def test_overrides_bypass_cache(self):
        alice = self.model([1], "alice.wav")
        for name in ("speaker_embedding", "prompt_tokens"):
            with self.subTest(name=name):
                value = mx.array([1])
                prompt = self.model([2], "alice.wav", **{name: value})
                self.assertIs(prompt[name], value)
                self.assertIs(self.model([3], "alice.wav"), alice)

    def test_waveforms_bypass_cache(self):
        for wav in (mx.zeros(4), np.zeros(4, dtype=np.float32)):
            with self.subTest(waveform=type(wav)):
                self.assertIsNot(self.model([1], wav), self.model([2], wav))

    def test_use_cache_false_refreshes_prompt(self):
        alice = self.model([1], "alice.wav")
        refreshed = self.model([2], "alice.wav", use_cache=False)
        self.assertIsNot(refreshed, alice)
        self.assertIs(self.model([3], "alice.wav"), refreshed)


class TestCAMPPlusPooling(unittest.TestCase):
    def test_partial_segments_exclude_padding(self):
        from mlx_audio.codec.models.stepaudio2.speaker import FusedCAMLayer

        layer = FusedCAMLayer(2, 2, 3, stride=1, padding=1, dilation=1, bias=False)
        for length in (1, 99, 100, 101, 103, 200, 201):
            x = mx.arange(length, dtype=mx.float32)[None, None]
            actual = layer.seg_pooling(x)
            expected = []
            for start in range(0, length, 100):
                end = min(start + 100, length)
                expected.extend([(start + end - 1) / 2] * (end - start))
            self.assertEqual(actual.shape, x.shape)
            self.assertTrue(bool(mx.allclose(actual, mx.array(expected)[None, None])))

    def test_statistics_use_sample_standard_deviation_without_epsilon(self):
        from mlx_audio.codec.models.stepaudio2.speaker import UnbiasedStatsPool

        x = mx.array([[[1.0, 3.0, 5.0], [7.0, 7.0, 7.0]]])
        actual = UnbiasedStatsPool()(x)
        self.assertTrue(bool(mx.allclose(actual, mx.array([[3.0, 7.0, 2.0, 0.0]]))))
        with self.assertRaisesRegex(ValueError, "two frames"):
            UnbiasedStatsPool()(x[..., :1])
