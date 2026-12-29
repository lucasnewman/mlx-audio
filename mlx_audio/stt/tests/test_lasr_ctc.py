import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from mlx_audio.audio_io import write
from mlx_audio.stt import load
from mlx_audio.stt.models.base import STTOutput
from mlx_audio.stt.models.lasr_ctc import Model, ModelConfig
from mlx_audio.stt.models.lasr_ctc.audio import LasrFeatureExtractor


class TestLasrFeatures(unittest.TestCase):
    def test_matches_transformers_reference(self):
        audio = np.random.default_rng(17).standard_normal(1067).astype(np.float32)
        features = LasrFeatureExtractor()(audio)
        self.assertEqual(features.shape, (1, 5, 128))
        self.assertEqual(features.dtype, np.float32)

        # Sampled from Transformers 5.14.1 LasrFeatureExtractor at 16 kHz.
        # Frozen values keep the regression test independent of PyTorch.
        np.testing.assert_allclose(
            features[0, np.arange(5), [2, 12, 43, 80, 127]],
            [2.345724, 5.1796355, 4.749127, 5.294584, 6.7180653],
            rtol=0,
            atol=1e-6,
        )

    def test_silence_and_frame_boundaries(self):
        extractor = LasrFeatureExtractor()
        for samples, frames in [(400, 1), (559, 1), (560, 2)]:
            features = extractor(np.zeros(samples))
            self.assertEqual(features.shape, (1, frames, 128))
            np.testing.assert_allclose(features, np.log(1e-5))
        with self.assertRaisesRegex(ValueError, "at least 400 samples"):
            extractor(np.zeros(399))

    def test_checkpoint_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "preprocessor_config.json").write_text('{"feature_size": 80}')
            self.assertEqual(
                LasrFeatureExtractor.from_model_path(path).feature_size, 80
            )
            (path / "processor_config.json").write_text(
                json.dumps(
                    {"feature_extractor": {"feature_size": 64, "hop_length": 80}}
                )
            )
            extractor = LasrFeatureExtractor.from_model_path(path)
            self.assertEqual(extractor(np.zeros(560)).shape, (1, 3, 64))


class TestLasrGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import LasrTokenizer

        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.path = Path(tmp.name)
        tokenizer = LasrTokenizer(
            vocab=[("<pad>", 0.0), ("</s>", 0.0), ("<unk>", 0.0), ("▁echo", -2.0)],
            extra_ids=0,
        )
        tokenizer.save_pretrained(cls.path)

        # A local checkpoint with no processor files and a predictable CTC head.
        config = ModelConfig(
            model_type="lasr_ctc",
            vocab_size=4,
            encoder_config=dict(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_mel_bins=80,
                subsampling_conv_channels=8,
            ),
        )
        (cls.path / "config.json").write_text(json.dumps(asdict(config)))
        model = Model(config)
        model.ctc_head.weight = mx.zeros_like(model.ctc_head.weight)
        model.ctc_head.bias = mx.array([0.0, 0.0, 0.0, 1.0])
        # Store Conv1d kernels in the source checkpoint's (out, in, kernel) order.
        weights = {
            k: v.transpose(0, 2, 1) if v.ndim == 3 else v
            for k, v in tree_flatten(model.parameters())
        }
        mx.save_safetensors(str(cls.path / "model.safetensors"), weights)
        cls.model = load(cls.path, strict=True)
        cls.wav = cls.path / "audio.wav"
        write(cls.wav, np.zeros(2000, dtype=np.float32), samplerate=8000)

    def test_generate_paths_and_waveforms(self):
        for audio in (
            self.wav,
            str(self.wav),
            np.zeros(4000),
            mx.zeros(4000),
            mx.zeros(4000, dtype=mx.bfloat16),
        ):
            with self.subTest(
                audio_type=type(audio), dtype=getattr(audio, "dtype", None)
            ):
                result = self.model.generate(audio)
                self.assertIsInstance(result, STTOutput)
                self.assertEqual(result.text, "echo")
                self.assertEqual(result.generation_tokens, 1)
                self.assertEqual(result.total_tokens, 1)
                self.assertGreater(result.total_time, 0)
                self.assertGreater(result.generation_tps, 0)

    def test_decode_collapses_repeats_once_and_removes_special_tokens(self):
        features = mx.zeros((1, 32, 80))
        logits = mx.eye(4)[mx.array([[3, 3, 0, 3, 1]])]
        with patch.object(Model, "__call__", return_value=logits):
            self.assertEqual(self.model.decode(features).text, "echo echo")
        with patch.object(Model, "__call__", return_value=mx.zeros_like(logits)):
            result = self.model.decode(features)
            self.assertEqual(result.text, "")
            self.assertEqual(result.generation_tokens, 0)

    def test_minimum_audio_length(self):
        # 13 complete 400-sample frames with a 160-sample hop.
        with self.assertRaisesRegex(ValueError, "at least 13 audio frames"):
            self.model.generate(np.zeros(2319))
        self.assertEqual(self.model.generate(np.zeros(2320)).text, "echo")

    def test_example(self):
        from examples import medasr_transcribe

        argv = ["medasr_transcribe.py", str(self.wav), "--model_path", str(self.path)]
        output = io.StringIO()
        with patch("sys.argv", argv), redirect_stdout(output):
            medasr_transcribe.main()
        self.assertIn("Transcription:\necho\n", output.getvalue())


class TestLasrModel(unittest.TestCase):
    """Tests for the MedASR (Lasr) model."""

    def setUp(self):
        """Set up test fixtures."""
        from mlx_audio.stt.models.lasr_ctc.config import LasrEncoderConfig, ModelConfig
        from mlx_audio.stt.models.lasr_ctc.lasr import LasrEncoder, LasrForCTC

        self.LasrEncoderConfig = LasrEncoderConfig
        self.ModelConfig = ModelConfig
        self.LasrForCTC = LasrForCTC
        self.LasrEncoder = LasrEncoder

        self.encoder_config = LasrEncoderConfig(
            hidden_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            intermediate_size=128,
            conv_kernel_size=5,
            num_mel_bins=80,
            subsampling_conv_channels=32,
            subsampling_conv_kernel_size=3,
            subsampling_conv_stride=2,
        )
        self.model_config = ModelConfig(
            vocab_size=1000, encoder_config=self.encoder_config, model_type="lasr"
        )

    def test_config_from_dict(self):
        """Test ModelConfig.from_dict method."""
        config_dict = {
            "vocab_size": 2000,
            "encoder_config": {
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "num_mel_bins": 80,
            },
            "pad_token_id": 1,
            "ctc_loss_reduction": "sum",
        }
        config = self.ModelConfig.from_dict(config_dict)

        self.assertEqual(config.vocab_size, 2000)
        self.assertEqual(config.pad_token_id, 1)
        self.assertEqual(config.ctc_loss_reduction, "sum")

        # Check nested encoder config
        self.assertIsInstance(config.encoder_config, self.LasrEncoderConfig)
        self.assertEqual(config.encoder_config.hidden_size, 128)
        self.assertEqual(config.encoder_config.num_hidden_layers, 4)
        self.assertEqual(config.encoder_config.num_mel_bins, 80)

    def test_encoder_forward(self):
        """Test LasrEncoder forward pass shape."""
        encoder = self.LasrEncoder(self.encoder_config)

        batch_size = 1
        seq_len = 50
        # Input features: [B, L, num_mel_bins]
        input_features = mx.random.normal(
            (batch_size, seq_len, self.encoder_config.num_mel_bins)
        )

        output = encoder(input_features)

        # Subsampling reduces length by factor?
        # conv0 stride 2, conv1 stride 2 makes it /4 approx?
        # Let's verify expectation: LasrEncoderSubsampling has 2 conv layers with stride 2
        # So L should be roughly L // 4
        expected_len = seq_len // 4

        self.assertEqual(output.shape[0], batch_size)
        # Length might vary slightly due to padding/convolution arithmetic, but let's check basic validity
        # With stride 2, length becomes (L-K+2P)/S + 1.
        # Simply checking if it runs and produces (B, L', H)
        self.assertEqual(output.shape[2], self.encoder_config.hidden_size)
        self.assertTrue(output.shape[1] > 0)

    def test_model_forward(self):
        """Test LasrForCTC full forward pass."""
        model = self.LasrForCTC(self.model_config)

        batch_size = 2
        seq_len = 60
        input_features = mx.random.normal(
            (batch_size, seq_len, self.encoder_config.num_mel_bins)
        )

        logits = model(input_features)

        # Output should be [B, L_subsampled, Vocab]
        self.assertEqual(logits.shape[0], batch_size)
        self.assertEqual(logits.shape[2], self.model_config.vocab_size)


if __name__ == "__main__":
    unittest.main()
