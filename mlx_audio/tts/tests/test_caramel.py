"""Caramel-2 uses three differently structured safetensors files."""

import io
import json
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from mlx_audio.convert import convert
from mlx_audio.registry import classify_model, model_type_from_config
from mlx_audio.tts.models.base import GenerationResult
from mlx_audio.tts.utils import load
from mlx_audio.utils import load_model


def tiny_config():
    block = dict(
        hidden_size=16, intermediate_size=32, num_layers=1, num_heads=2, head_dim=8
    )
    return dict(
        model="caramel-2",
        sample_rate=48000,
        patch_size=4,
        feat_dim=4,
        max_length=64,
        fsq_dim=64,  # Make fsq_layer.out_proj eligible for 64-wide quantization.
        fsq_scale=9,
        vocoder_rates=[2],
        backbone=dict(
            **block,
            vocab_size=128,
            num_kv_heads=1,
            rms_eps=1e-5,
            rope_theta=10000,
            max_pos=64,
            rope_orig_max_pos=64,
            rope_short_factor=[1.0] * 4,
            rope_long_factor=[1.0] * 4,
            residual_layers=1,
            residual_no_rope=True,
        ),
        encoder=block,
        flow=block,
    )


class TestCaramel(unittest.TestCase):
    def test_public_config(self):
        import mlx_audio.tts.models.caramel as caramel

        self.assertTrue(hasattr(caramel, "ModelConfig"))
        config = caramel.ModelConfig.from_dict(
            {**tiny_config(), "model_path": "snapshot"}
        )
        self.assertEqual(config.model_type, "caramel")
        self.assertEqual(config.vocoder_rates, [2])
        self.assertEqual(caramel.Model(config).sample_rate, 48000)

    def test_publisher_config(self):
        model_type = model_type_from_config(tiny_config())
        self.assertEqual(model_type, "caramel")
        self.assertEqual(classify_model(model_type), "tts")
        self.assertEqual(classify_model("", "naklecha/caramel-2"), "tts")
        self.assertEqual(
            model_type_from_config({"model_type": "other", "model": "caramel-2"}),
            "other",
        )

    def _checkpoint(self):
        from mlx_audio.tts.models.caramel import Model, ModelConfig

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        config = tiny_config()
        (path / "config.json").write_text(json.dumps(config))
        Tokenizer(WordLevel({"test": 2, "<unk>": 3}, unk_token="<unk>")).save(
            str(path / "tokenizer.json")
        )
        model = Model(ModelConfig.from_dict(config))
        weights = {}
        for name, value in tree_flatten(model.parameters()):
            if name.startswith("estimator."):
                name = "feat_decoder." + name
            if name.endswith("qkv_proj.weight"):
                for proj, w in zip("qkv", mx.split(value, [16, 24])):
                    weights[name.replace("qkv_proj", proj + "_proj")] = w
            elif name.endswith("gate_up_proj.weight"):
                for proj, w in zip(("gate", "up"), mx.split(value, 2)):
                    weights[name.replace("gate_up_proj", proj + "_proj")] = w
            else:
                weights[name] = value
        # Tie the stop logits so the caller's patch budget determines the tail.
        weights["stop_head.weight"] = mx.zeros_like(weights["stop_head.weight"])
        mx.save_safetensors(str(path / "model.safetensors"), weights)
        voices = {}
        for v in ("caramel-2-female", "caramel-2-male"):
            for key in ("bk", "bv", "rk", "rv"):
                voices[f"{v}.{key}"] = mx.zeros((1, 1, 1, 2, 8))
            voices[f"{v}.vec"] = mx.ones((4,))
        mx.save_safetensors(str(path / "voices.safetensors"), voices)
        vocoder = {
            "in0.w": mx.ones((4, 7, 1)) * 0.1,
            "in0.b": mx.zeros((4,)),
            "in1.w": mx.ones((4, 1, 4)) * 0.1,
            "in1.b": mx.zeros((4,)),
            "b0.sr_scale": mx.ones((4,)),
            "b0.sr_bias": mx.zeros((4,)),
            "b0.up_a": mx.ones((4,)),
            "b0.up_w": mx.ones((2, 4, 4)) * 0.1,
            "b0.up_b": mx.zeros((2,)),
            "out.a": mx.ones((2,)),
            "out.w": mx.ones((1, 7, 2)) * 0.1,
            "out.b": mx.zeros((1,)),
        }
        for i in range(3):
            for k, val in dict(
                a0=mx.ones((2,)),
                a2=mx.ones((2,)),
                w1=mx.ones((2, 7, 1)) * 0.01,
                b1=mx.zeros((2,)),
                w3=mx.ones((2, 1, 2)) * 0.01,
                b3=mx.zeros((2,)),
            ).items():
                vocoder[f"b0.r{i}.{k}"] = val
        mx.save_safetensors(str(path / "vocoder.safetensors"), vocoder)
        return path

    def test_local_load_and_pause_tokens(self):
        model = load_model(str(self._checkpoint()))
        self.assertEqual(model.sample_rate, 48000)
        self.assertEqual(
            model.tokenizer.encode("test<p:200> test <p:500><p:900>"),
            [1, 2, 73442, 2, 73443, 73444],
        )
        self.assertEqual(
            model.base_lm.layers[0].self_attn.qkv_proj.weight.dtype, mx.bfloat16
        )
        self.assertEqual(
            model.estimator.decoder.layers[0].mlp.gate_up_proj.weight.shape, (64, 16)
        )

    def test_conversion_keeps_voices_and_vocoder_separate(self):
        source = self._checkpoint()
        with tempfile.TemporaryDirectory() as output:
            convert(str(source), output, model_domain="tts")
            for name in ("voices.safetensors", "vocoder.safetensors", "tokenizer.json"):
                self.assertEqual(
                    (Path(output) / name).read_bytes(), (source / name).read_bytes()
                )

            original = load(source)
            converted = load(output)
            options = {"text": "test", "best_of": 1, "steps": 3, "max_tokens": 2}
            expected = next(original.generate(**options))
            actual = next(converted.generate(**options))
            self.assertTrue(mx.array_equal(actual.audio, expected.audio).item())

    def test_4bit_conversion_preserves_packed_weights_on_reload(self):
        source = self._checkpoint()
        with tempfile.TemporaryDirectory() as output:
            convert(str(source), output, model_domain="tts", quantize=True, q_bits=4)
            saved = mx.load(str(Path(output) / "model.safetensors"))
            packed = saved["fsq_layer.out_proj.weight"]
            self.assertEqual(packed.dtype, mx.uint32)

            model = load(output)
            weight = model.fsq_layer.out_proj.weight
            self.assertEqual(weight.dtype, mx.uint32)
            self.assertTrue(mx.array_equal(weight, packed).item())
            result = next(model.generate("test", best_of=1, steps=3, max_tokens=2))
            self.assertEqual(result.samples, 16)
            self.assertTrue(mx.all(mx.isfinite(result.audio)).item())

    def test_stream_matches_one_take_and_flushes_tail(self):
        model = load(self._checkpoint())
        for patches in (3, 4):
            options = dict(
                text="test",
                voice="caramel-2-male",
                seed=31,
                steps=3,
                best_of=1,
                max_tokens=patches,
            )
            (result,) = model.generate(**options)
            chunks = list(model.generate(**options, stream=True))
            self.assertIsInstance(result, GenerationResult)
            self.assertEqual(result.samples, 8 * patches)
            self.assertEqual(result.token_count, patches)
            self.assertEqual(result.prompt["tokens"], 3)
            self.assertTrue(mx.all(mx.isfinite(result.audio)).item())
            self.assertGreater(mx.max(mx.abs(result.audio)).item(), 0)
            self.assertEqual([c.samples for c in chunks], [16, 8 * (patches - 2)])
            self.assertEqual([c.token_count for c in chunks], [2, patches - 2])
            self.assertEqual([c.prompt["tokens"] for c in chunks], [3, 0])
            self.assertEqual(chunks[1].prompt["tokens-per-sec"], 0)
            self.assertEqual([c.is_final_chunk for c in chunks], [False, True])
            self.assertEqual([c.segment_idx for c in chunks], [0, 0])
            self.assertTrue(all(c.is_streaming_chunk for c in chunks))
            self.assertTrue(
                mx.allclose(
                    mx.concatenate([c.audio for c in chunks]), result.audio, atol=1e-5
                ).item()
            )

    def test_batch_updates_outlier_limit_as_more_takes_finish(self):
        model = load(self._checkpoint())

        def step(lm_h, pred, pos, *caches):
            # Two stops imply a cutoff at 12. The third moves it to 14.
            count = next(counts)
            return mx.array([count >= n for n in (4, 8, 9, 14)]), lm_h, lm_h, *caches

        with patch.object(type(model), "_ar_step", return_value=step):
            for limit, expected in [(None, 14), (13, 13)]:
                counts = iter(range(1, 15))
                patches = list(
                    model._patches(
                        [1, 2, 101], "caramel-2-female", 0, 2, "flat125", 4, limit
                    )
                )
                self.assertEqual(len(patches), expected)
                self.assertEqual(
                    patches[-1][1], [4, 8, 9, 14 if limit is None else None]
                )
                self.assertTrue(patches[-1][2])

    def test_offline_preserves_rng_and_ranks_four_takes(self):
        from mlx_audio.tts.models.caramel import caramel

        model = load(self._checkpoint())
        before = mx.random.state[0].tolist()
        with patch.object(caramel, "_score_candidates", return_value=2) as rank:
            (result,) = model.generate(text="test", steps=3, max_tokens=2)
        rank.assert_called_once()
        takes, _, rate = rank.call_args.args
        self.assertEqual(len(takes), 4)
        self.assertEqual(rate, result.sample_rate)
        self.assertFalse(result.is_streaming_chunk)
        self.assertTrue(mx.array_equal(result.audio, mx.array(takes[2][1])).item())
        self.assertEqual(mx.random.state[0].tolist(), before)

    def test_ranked_result_counts_only_the_selected_take(self):
        from mlx_audio.tts.models.caramel import caramel

        model = load(self._checkpoint())
        latent = mx.zeros((4, model.patch_size, model.feat_dim))
        patches = [(latent, [4, 5, 6, None], i == 6) for i in range(7)]
        with (
            patch.object(type(model), "_patches", return_value=iter(patches)),
            patch.object(caramel, "_score_candidates", return_value=1),
        ):
            (result,) = model.generate(text="test")
        self.assertEqual(result.samples, 8 * 5)
        self.assertEqual(result.token_count, 5)

    def test_ranker_prefers_clean_stop_and_matching_voice(self):
        from mlx_audio.tts.models.caramel.ranking import _score_candidates

        # One full patch per take, with identical samples to isolate each term.
        samples = np.zeros(7680, dtype=np.float32)
        ref = np.array([1.0, 0.0], dtype=np.float32)
        match = (ref[None, :], samples, True)
        truncated = (ref[None, :], samples, False)
        other = (np.array([[0.0, 1.0]], dtype=np.float32), samples, True)
        self.assertEqual(_score_candidates([truncated, match], ref, 48000), 1)
        self.assertEqual(_score_candidates([other, match], ref, 48000), 1)
        self.assertEqual(_score_candidates([match, other], ref, 48000), 0)

    def test_invalid_controls(self):
        model = load(self._checkpoint())
        for kwargs in (
            {"text": " "},
            {"voice": "missing"},
            {"style": "bogus"},
            {"steps": 1},
            {"best_of": 0},
            {"stream": True, "best_of": 2},
            {"schedule": "bad"},
            {"max_tokens": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                list(model.generate(**{"text": "test", **kwargs}))

    def test_server_rejects_invalid_requests_before_sending_headers(self):
        try:
            from fastapi.testclient import TestClient

            from mlx_audio.server import app, model_provider
        except ModuleNotFoundError as error:
            if error.name not in {"fastapi", "uvicorn", "webrtcvad", "multipart"}:
                raise
            self.skipTest(f"server extras missing: {error}")

        model = load(self._checkpoint())
        with (
            patch.object(model_provider, "load_model", return_value=model),
            TestClient(app, raise_server_exceptions=False) as client,
        ):
            for stream in (False, True):
                request = dict(
                    model="caramel", input="test", stream=stream, response_format="wav"
                )
                for fields, detail in (
                    ({"voice": "alloy"}, "Unknown voice"),
                    ({"instruct": "bogus"}, "Unknown tone"),
                    ({"input": " "}, "empty"),
                    ({"input": "<p:200>" * 60}, "context length"),
                    ({"max_tokens": 0}, "max_tokens"),
                    # An existing path must be rejected before any audio decoding.
                    ({"ref_audio": __file__}, "preset voices"),
                ):
                    with self.subTest(stream=stream, fields=fields):
                        response = client.post(
                            "/v1/audio/speech", json={**request, **fields}
                        )
                        self.assertEqual(response.status_code, 400)
                        self.assertIn(detail, response.json()["detail"])
                for fields in ({}, {"ref_audio": []}):
                    with self.subTest(stream=stream, fields=fields):
                        response = client.post(
                            "/v1/audio/speech",
                            json={**request, **fields, "max_tokens": 1},
                        )
                        self.assertEqual(response.status_code, 200)
                        with wave.open(io.BytesIO(response.content)) as audio:
                            self.assertTrue(audio.readframes(1))

    def test_missing_voice_file(self):
        path = self._checkpoint()
        (path / "voices.safetensors").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "voices.safetensors"):
            load(path)
