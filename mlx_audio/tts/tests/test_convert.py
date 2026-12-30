import json
import sys  # Import sys to patch argv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from mlx_audio.convert import (
    Domain,
    _discover_detection_hints,
    configure_parser,
    convert,
    get_model_type,
    main,
)
from mlx_audio.tts.utils import load_model


class TestModelTypeDetection(unittest.TestCase):
    def test_higgs_v3_upstream_model_type_resolves_to_local_implementation(self):
        with patch(
            "mlx_audio.convert.get_model_types", return_value={"higgs_audio_v3"}
        ):
            hints = _discover_detection_hints(Domain.TTS.value)

        self.assertIn(
            "higgs_multimodal_qwen3",
            hints["model_type_aliases"]["higgs_audio_v3"],
        )

        with (
            patch(
                "mlx_audio.convert.get_model_types",
                return_value={"dense", "higgs_audio_v3"},
            ),
            patch("mlx_audio.convert.get_detection_hints", return_value=hints),
        ):
            model_type = get_model_type(
                {"model_type": "higgs_multimodal_qwen3"},
                Path("model"),
                Domain.TTS,
            )

        self.assertEqual(model_type, "higgs_audio_v3")

    def test_config_key_score_ties_use_model_type_name_as_tiebreaker(self):
        hints = {
            "model_type_aliases": {},
            "config_keys": {
                "z_model": {"shared_key"},
                "a_model": {"shared_key"},
            },
            "path_patterns": {},
        }

        with (
            patch(
                "mlx_audio.convert.get_model_types",
                return_value={"z_model", "a_model"},
            ),
            patch("mlx_audio.convert.get_detection_hints", return_value=hints),
        ):
            model_type = get_model_type({"shared_key": True}, Path("model"), Domain.TTS)

        self.assertEqual(model_type, "a_model")

    def test_fallback_model_type_is_deterministic(self):
        hints = {
            "model_type_aliases": {},
            "config_keys": {},
            "path_patterns": {},
        }

        with (
            patch(
                "mlx_audio.convert.get_model_types",
                return_value={"z_model", "a_model"},
            ),
            patch("mlx_audio.convert.get_detection_hints", return_value=hints),
        ):
            model_type = get_model_type({}, Path("model"), Domain.TTS)

        self.assertEqual(model_type, "a_model")


class TestConvertCustomCheckpointNames(unittest.TestCase):
    """Convert checkpoints whose weights are not in model*.safetensors."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "source"
        self.output = Path(tmp.name) / "output"
        self.source.mkdir()

    def save_source(self, config, **files):
        (self.source / "config.json").write_text(json.dumps(config))
        for name, weights in files.items():
            mx.save_safetensors(str(self.source / f"{name}.safetensors"), weights)

    def save_kokoro(self):
        """Save a tiny Kokoro with the names and layouts of the published file."""
        from mlx_audio.tts.models.kokoro.kokoro import Model, ModelConfig

        config = {
            "model_type": "kokoro",
            "istftnet": {
                "upsample_kernel_sizes": [4, 4],
                "upsample_rates": [2, 2],
                "gen_istft_hop_size": 5,
                "gen_istft_n_fft": 20,
                "resblock_dilation_sizes": [[1, 3, 5]],
                "resblock_kernel_sizes": [3],
                "upsample_initial_channel": 32,
            },
            "dim_in": 16,
            "dropout": 0.0,
            "hidden_dim": 64,
            "max_conv_dim": 64,
            "max_dur": 5,
            "multispeaker": True,
            "n_layer": 1,
            "n_mels": 80,
            "n_token": 8,
            "style_dim": 128,
            "text_encoder_kernel_size": 5,
            "plbert": {
                "hidden_size": 64,
                "num_attention_heads": 2,
                "intermediate_size": 64,
                "max_position_embeddings": 32,
                "num_hidden_layers": 1,
            },
            "vocab": {"a": 1, "b": 2},
        }
        params = dict(
            tree_flatten(Model(ModelConfig.from_dict(dict(config))).parameters())
        )
        torch_names = {
            "Wx_forward": "weight_ih_l0",
            "Wh_forward": "weight_hh_l0",
            "bias_ih_forward": "bias_ih_l0",
            "bias_hh_forward": "bias_hh_l0",
            "Wx_backward": "weight_ih_l0_reverse",
            "Wh_backward": "weight_hh_l0_reverse",
            "bias_ih_backward": "bias_ih_l0_reverse",
            "bias_hh_backward": "bias_hh_l0_reverse",
        }
        conv = ("weight_v", "F0_proj.weight", "N_proj.weight")
        source = {}
        for key, value in params.items():
            base, _, name = key.rpartition(".")
            if key.endswith(conv) or ("noise_convs" in key and name == "weight"):
                value = mx.contiguous(value.transpose(0, 2, 1))
            source[f"{base}.{torch_names.get(name, name)}"] = value
        self.save_source(config, **{"kokoro-v1_0": source})
        return params

    def test_kokoro_dtype_conversion_replaces_the_source_checkpoint(self):
        params = self.save_kokoro()

        convert(str(self.source), str(self.output), dtype="bfloat16")

        self.assertEqual(
            [p.name for p in self.output.glob("*.safetensors")], ["model.safetensors"]
        )
        loaded = dict(tree_flatten(load_model(self.output, strict=True).parameters()))
        self.assertEqual(loaded.keys(), params.keys())
        for key, value in params.items():
            self.assertEqual(loaded[key].dtype, mx.bfloat16, key)
            self.assertTrue(
                mx.array_equal(loaded[key], value.astype(mx.bfloat16)).item(), key
            )

    def test_quantized_kokoro_loads(self):
        self.save_kokoro()

        convert(str(self.source), str(self.output), quantize=True, q_bits=4)

        model = load_model(self.output, strict=True)
        self.assertIsInstance(model.bert_encoder, nn.QuantizedLinear)

    def test_retry_rejects_stale_source_before_writing(self):
        self.save_kokoro()
        self.output.mkdir()
        stale = self.output / "kokoro-v1_0.safetensors"
        original = (self.source / stale.name).read_bytes()
        stale.write_bytes(original)
        config = self.output / "config.json"
        config.write_text("{}")

        with self.assertRaisesRegex(
            FileExistsError, r"kokoro-v1_0\.safetensors.*clean output directory"
        ):
            convert(str(self.source), str(self.output), quantize=True, q_bits=4)

        self.assertEqual(stale.read_bytes(), original)
        self.assertEqual(config.read_text(), "{}")
        self.assertFalse((self.output / "model.safetensors").exists())

    def test_retry_can_replace_standard_model_file(self):
        self.save_kokoro()
        (self.source / "kokoro-v1_0.safetensors").rename(
            self.source / "model.safetensors"
        )
        convert(str(self.source), str(self.output), dtype="bfloat16")
        convert(str(self.source), str(self.output), quantize=True, q_bits=4)

        model = load_model(self.output, strict=True)
        self.assertIsInstance(model.bert_encoder, nn.QuantizedLinear)

    def test_kokoro_with_root_voice_only_copies_the_voice(self):
        self.save_kokoro()
        voice = self.source / "af_heart.safetensors"
        mx.save_safetensors(str(voice), {"voice": mx.ones((8, 1, 256))})

        convert(str(self.source), str(self.output), dtype="bfloat16")

        self.assertEqual(
            {p.name for p in self.output.glob("*.safetensors")},
            {"model.safetensors", voice.name},
        )
        self.assertEqual((self.output / voice.name).read_bytes(), voice.read_bytes())
        model = load_model(self.output, strict=True)
        self.assertEqual(model.bert_encoder.weight.dtype, mx.bfloat16)

        # The preserved voice must not be mistaken for a stale checkpoint.
        convert(str(self.source), str(self.output), quantize=True, q_bits=4)
        model = load_model(self.output, strict=True)
        self.assertIsInstance(model.bert_encoder, nn.QuantizedLinear)

    def test_consolidated_checkpoint_is_not_copied(self):
        # Mistral repos hold the same weights in both files, under other names.
        weights = {"linear.weight": mx.ones((64, 64))}
        self.save_source(
            {"model_type": "fake"}, consolidated=weights, model={"hf.name": mx.ones(1)}
        )
        for name in ("tokenizer-sidecar", "conds"):
            mx.save_safetensors(
                str(self.source / f"{name}.safetensors"), {"x": mx.ones(1)}
            )

        class Model(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.linear = nn.Linear(64, 64, bias=False)

        with (
            patch("mlx_audio.convert.get_model_type", return_value="fake"),
            patch(
                "mlx_audio.convert.get_model_class",
                return_value=MagicMock(spec=["Model"], Model=Model),
            ),
        ):
            convert(
                str(self.source), str(self.output), quantize=True, model_domain="tts"
            )

        self.assertEqual(
            {p.name for p in self.output.glob("*.safetensors")},
            {
                "model.safetensors",
                "tokenizer-sidecar.safetensors",
                "conds.safetensors",
            },
        )


class TestConvert(unittest.TestCase):
    def setUp(self):
        self.parser = configure_parser()

        # Mock the actual convert function
        self.convert_mock = MagicMock()
        self.patcher = patch("mlx_audio.convert.convert", new=self.convert_mock)
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()

    def test_basic_conversion(self):
        test_args = [
            "--hf-path",
            "dummy_hf",
            "--mlx-path",
            "dummy_mlx",
            "--dtype",
            "float16",
        ]
        # Patch sys.argv for this test run
        with patch.object(sys, "argv", ["convert.py"] + test_args):
            main()

        self.convert_mock.assert_called_once_with(
            hf_path="dummy_hf",
            mlx_path="dummy_mlx",
            quantize=False,
            q_group_size=None,
            q_bits=None,
            q_mode="affine",
            quant_predicate=None,
            dtype="float16",
            upload_repo=None,
            revision=None,
            dequantize=False,
            model_domain=None,
        )

    def test_quantized_conversion(self):
        test_args = [
            "--hf-path",
            "dummy_hf",
            "--quantize",
            "--q-group-size",
            "128",
            "--q-bits",
            "8",
        ]
        # Patch sys.argv for this test run
        with patch.object(sys, "argv", ["convert.py"] + test_args):
            main()

        self.convert_mock.assert_called_once_with(
            hf_path="dummy_hf",
            mlx_path="mlx_model",  # Default mlx_path
            quantize=True,
            q_group_size=128,
            q_bits=8,
            q_mode="affine",
            quant_predicate=None,
            dtype=None,  # Default dtype is None
            upload_repo=None,
            revision=None,
            dequantize=False,
            model_domain=None,
        )

    def test_quantized_conversion_invalid_group_size_raises_error(self):
        """Tests if main raises ValueError for invalid group size."""
        test_args = [
            "--hf-path",
            "dummy_hf",
            "--quantize",
            "--q-group-size",
            "100",  # Invalid: not 64 or 128
            "--q-bits",
            "4",
        ]

        # Configure the mock to raise ValueError when called with q_group_size=100
        def side_effect(*args, **kwargs):
            if kwargs.get("q_group_size") == 100:
                raise ValueError(
                    "[quantize] The requested group size 100 is not supported."
                )
            return MagicMock()  # Default return for other calls if needed

        self.convert_mock.side_effect = side_effect

        # Patch sys.argv and assert ValueError is raised
        with patch.object(sys, "argv", ["convert.py"] + test_args):
            with self.assertRaisesRegex(
                ValueError, "requested group size 100 is not supported"
            ):
                main()

        # Verify the mock was called (even though it raised an error)
        self.convert_mock.assert_called_once_with(
            hf_path="dummy_hf",
            mlx_path="mlx_model",
            quantize=True,
            q_group_size=100,
            q_bits=4,
            q_mode="affine",
            quant_predicate=None,
            dtype=None,  # Default dtype is None
            upload_repo=None,
            revision=None,
            dequantize=False,
            model_domain=None,
        )

    def test_quantization_recipes(self):
        for recipe in ["mixed_2_6", "mixed_3_6", "mixed_4_6"]:
            with self.subTest(recipe=recipe):
                self.convert_mock.reset_mock()  # Reset mock for each subtest
                test_args = ["--hf-path", "dummy_hf", "--quant-predicate", recipe]
                # Patch sys.argv for this test run
                with patch.object(sys, "argv", ["convert.py"] + test_args):
                    main()

                self.convert_mock.assert_called_once_with(  # Changed to assert_called_once_with
                    hf_path="dummy_hf",
                    mlx_path="mlx_model",  # Default mlx_path
                    quantize=False,  # Default quantize
                    q_group_size=None,  # Default q_group_size
                    q_bits=None,  # Default q_bits
                    q_mode="affine",
                    quant_predicate=recipe,
                    dtype=None,  # Default dtype is None
                    upload_repo=None,  # Default upload_repo
                    revision=None,
                    dequantize=False,  # Default dequantize
                    model_domain=None,
                )
                # No need to reset mock here, it's handled at the start of the loop

    def test_dequantize_flag(self):
        test_args = ["--hf-path", "dummy_hf", "--dequantize"]
        # Patch sys.argv for this test run
        with patch.object(sys, "argv", ["convert.py"] + test_args):
            main()

        self.convert_mock.assert_called_once_with(
            hf_path="dummy_hf",
            mlx_path="mlx_model",  # Default mlx_path
            quantize=False,
            q_group_size=None,
            q_bits=None,
            q_mode="affine",
            quant_predicate=None,
            dtype=None,  # Default dtype is None
            upload_repo=None,
            revision=None,
            dequantize=True,
            model_domain=None,
        )

    def test_upload_repo_argument(self):
        test_args = ["--hf-path", "dummy_hf", "--upload-repo", "my/repo"]
        # Patch sys.argv for this test run
        with patch.object(sys, "argv", ["convert.py"] + test_args):
            main()

        self.convert_mock.assert_called_once_with(
            hf_path="dummy_hf",
            mlx_path="mlx_model",  # Default mlx_path
            quantize=False,
            q_group_size=None,
            q_bits=None,
            q_mode="affine",
            quant_predicate=None,
            dtype=None,  # Default dtype is None
            upload_repo="my/repo",
            revision=None,
            dequantize=False,
            model_domain=None,
        )

    def test_q_mode_argument(self):
        test_args = ["--hf-path", "dummy_hf", "--quantize", "--q-mode", "mxfp4"]
        with patch.object(sys, "argv", ["convert.py"] + test_args):
            main()

        self.convert_mock.assert_called_once_with(
            hf_path="dummy_hf",
            mlx_path="mlx_model",
            quantize=True,
            q_group_size=None,
            q_bits=None,
            q_mode="mxfp4",
            quant_predicate=None,
            dtype=None,
            upload_repo=None,
            revision=None,
            dequantize=False,
            model_domain=None,
        )


class TestTTSSupportingFiles(unittest.TestCase):
    def test_default_copy_preserves_root_and_nested_files(self):
        import tempfile

        import mlx.nn as nn

        from mlx_audio.tts.utils import convert as convert_tts

        with tempfile.TemporaryDirectory() as td:
            source, dest = Path(td) / "source", Path(td) / "dest"
            (source / "voices").mkdir(parents=True)
            (source / "vocab.txt").write_text("hello")
            (source / "voices/nina.safetensors").write_bytes(b"voice")
            with patch(
                "mlx_audio.tts.utils.fetch_from_hub", return_value=(nn.Linear(2, 2), {})
            ):
                convert_tts(hf_path=str(source), mlx_path=str(dest))

            self.assertEqual((dest / "vocab.txt").read_text(), "hello")
            self.assertEqual((dest / "voices/nina.safetensors").read_bytes(), b"voice")


if __name__ == "__main__":
    unittest.main()
