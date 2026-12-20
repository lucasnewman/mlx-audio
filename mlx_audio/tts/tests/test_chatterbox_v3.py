import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import numpy as np
from safetensors.numpy import load_file

from mlx_audio.tts.models.chatterbox.scripts.convert import (
    CHATTERBOX_VARIANTS,
    download_chatterbox_weights,
    generate_readme,
    mlx_to_numpy,
    resolve_variant,
    save_mlx_safetensors,
)
from mlx_audio.tts.models.chatterbox.t3.t3 import T3


class ChatterboxV3ConversionTest(unittest.TestCase):
    def test_transposed_weights_round_trip_in_logical_order(self):
        source = mx.arange(24).reshape(2, 3, 4)
        transposed = mx.swapaxes(source, 1, 2)

        converted = mlx_to_numpy({"weight": transposed})
        self.assertTrue(converted["weight"].flags.c_contiguous)

        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "model.safetensors"
            save_mlx_safetensors(converted, path)
            restored = load_file(path)["weight"]

        expected = np.arange(24).reshape(2, 3, 4).swapaxes(1, 2)
        np.testing.assert_array_equal(restored, expected)

    def test_safetensors_writer_materializes_strided_numpy_views(self):
        source = np.arange(24).reshape(2, 3, 4)
        transposed = source.swapaxes(1, 2)
        self.assertFalse(transposed.flags.c_contiguous)

        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "model.safetensors"
            save_mlx_safetensors({"weight": transposed}, path)
            restored = load_file(path)["weight"]

        np.testing.assert_array_equal(restored, transposed)

    def test_v3_resolves_exact_source_files(self):
        name, variant = resolve_variant("v3")

        self.assertEqual(name, "v3")
        self.assertEqual(variant.t3_filename, "t3_mtl23ls_v3.safetensors")
        self.assertEqual(
            variant.tokenizer_filename,
            "grapheme_mtl_merged_expanded_v1.json",
        )
        self.assertTrue(variant.multilingual)
        self.assertEqual(variant.text_preprocessing, "NFKD,fullcase")

    @patch("huggingface_hub.snapshot_download")
    def test_v3_download_does_not_fetch_other_large_checkpoints(
        self, snapshot_download
    ):
        snapshot_download.return_value = "/tmp/chatterbox-v3"

        result = download_chatterbox_weights(
            "ResembleAI/chatterbox",
            Path("/tmp/cache"),
            CHATTERBOX_VARIANTS["v3"],
        )

        self.assertEqual(result, Path("/tmp/chatterbox-v3"))
        patterns = snapshot_download.call_args.kwargs["allow_patterns"]
        self.assertEqual(
            patterns,
            [
                "ve.safetensors",
                "t3_mtl23ls_v3.safetensors",
                "s3gen.safetensors",
                "grapheme_mtl_merged_expanded_v1.json",
                "Cangjie5_TC.json",
            ],
        )

    def test_v3_model_card_records_variant_and_language(self):
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir)
            generate_readme(path, "local/chatterbox-v3", "v3")
            card = (path / "README.md").read_text()

        self.assertIn("Chatterbox Multilingual V3", card)
        self.assertIn('lang_code="fr"', card)
        self.assertIn("license: mit", card)


class ChatterboxT3InferenceParityTest(unittest.TestCase):
    def test_inference_context_contains_two_bos_positions(self):
        embeds = mx.arange(2 * 5 * 3).reshape(2, 5, 3)
        prepare_input_embeds = MagicMock(return_value=(embeds, 3))
        fake = SimpleNamespace(
            hp=SimpleNamespace(start_speech_token=6561),
            prepare_input_embeds=prepare_input_embeds,
            speech_emb=lambda _: mx.full((1, 1, 3), 7.0),
            speech_pos_emb=SimpleNamespace(
                get_fixed_embedding=lambda _: mx.full((1, 1, 3), 2.0)
            ),
        )
        text_tokens = mx.array([[10, 20], [10, 20]])

        context = T3._prepare_inference_context(
            fake,
            t3_cond=None,
            text_tokens=text_tokens,
            cfg_weight=0.5,
        )

        self.assertEqual(context.shape, (2, 6, 3))
        self.assertTrue(mx.array_equal(context[:, :-1], embeds))
        self.assertTrue(mx.array_equal(context[:, -1:], mx.full((2, 1, 3), 9.0)))
        speech_tokens = prepare_input_embeds.call_args.kwargs["speech_tokens"]
        self.assertEqual(speech_tokens.shape, (2, 1))
        self.assertTrue(mx.all(speech_tokens == 6561).item())

    @staticmethod
    def _fake_t3(step_logits):
        return SimpleNamespace(
            hp=SimpleNamespace(start_speech_token=0, stop_speech_token=-1),
            _prepare_inference_context=lambda **_: mx.zeros((1, 1, 1)),
            tfmr=SimpleNamespace(model=lambda **_: mx.zeros((1, 1, 1))),
            speech_head=lambda _: mx.array([[step_logits]]),
            speech_emb=lambda _: mx.zeros((1, 1, 1)),
            speech_pos_emb=SimpleNamespace(
                get_fixed_embedding=lambda _: mx.zeros((1, 1, 1))
            ),
        )

    def _sample(self, step_logits, max_new_tokens, **kwargs):
        with patch(
            "mlx_audio.tts.models.chatterbox.t3.t3.make_prompt_cache",
            return_value=None,
        ):
            tokens = T3.inference(
                self._fake_t3(step_logits),
                t3_cond=None,
                text_tokens=mx.array([1, 2]),
                max_new_tokens=max_new_tokens,
                repetition_penalty=1.0,
                cfg_weight=0.0,
                **kwargs,
            )
        return tokens[0, 1:].tolist()

    def test_temperature_scales_logits_before_min_p_and_top_p(self):
        for top_p, min_p in [(1.0, 0.05), (0.95, 0.0), (0.95, 0.05)]:
            with self.subTest(top_p=top_p, min_p=min_p):
                mx.random.seed(0)
                tokens = self._sample(
                    [0.0, -2.8],
                    max_new_tokens=400,
                    temperature=0.8,
                    top_p=top_p,
                    min_p=min_p,
                )
                self.assertEqual(len(tokens), 400)
                self.assertEqual(tokens.count(1), 0)

    def test_zero_temperature_is_greedy(self):
        tokens = self._sample(
            [0.0, 1.0, 0.5], max_new_tokens=5, temperature=0.0, top_p=0.95, min_p=0.05
        )
        self.assertEqual(tokens, [1] * 5)

    def test_top_p_uses_probabilities_renormalized_after_min_p(self):
        # Min-p drops the last token. The renormalized first probability is
        # just above 0.95 in the first case and just below it in the second.
        temperature = 1.2
        for probs, expected in [
            ([0.94, 0.048, 0.012], [True, False, False]),
            ([0.92, 0.049, 0.031], [True, True, False]),
        ]:
            with (
                self.subTest(probs=probs),
                patch(
                    "mlx_audio.lm.sample_utils.categorical_sampling",
                    return_value=mx.array([0]),
                ) as sample,
            ):
                logits = (temperature * np.log(probs)).tolist()
                self._sample(logits, 1, temperature=temperature, top_p=0.95, min_p=0.05)
                filtered = sample.call_args.args[0]
                self.assertEqual(mx.isfinite(filtered).tolist(), [expected])


if __name__ == "__main__":
    unittest.main()
