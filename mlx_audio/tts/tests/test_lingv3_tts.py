import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from mlx_audio.audio_io import write as audio_write
from mlx_audio.dsp import compute_fbank_kaldi
from mlx_audio.stt.tests.test_ming_v3_asr import tiny_text_config
from mlx_audio.tts.generate import generate_audio
from mlx_audio.tts.models.bailingmm.bailingmm import AudioVAE as SharedAudioVAE
from mlx_audio.tts.models.bailingmm.bailingmm import Decoder, DiT
from mlx_audio.tts.models.lingv3_tts import Model
from mlx_audio.tts.models.lingv3_tts.conversion import copy_supporting_files
from mlx_audio.tts.models.lingv3_tts.flow import FlowLoss
from mlx_audio.tts.models.lingv3_tts.lingv3_tts import AudioVAE as TinyAudioVAE
from mlx_audio.tts.models.lingv3_tts.prompt import (
    build_prompt,
    control_instruction,
    podcast_transcript,
    validate_podcast,
)
from mlx_audio.tts.models.lingv3_tts.speaker import SpeakerEncoder
from mlx_audio.utils import resample_audio

TOKENS = dict(
    audio_start_token_id=21,
    audio_patch_token_id=22,
    audio_end_token_id=23,
    speaker_start_token_id=24,
    speaker_end_token_id=25,
)


class Tokenizer:
    eos_token_id = 26

    def __init__(self):
        self.pieces = []

    def encode(self, text, **kwargs):
        self.pieces.append(text)
        return [1] * len(text)


class ConstantDiT(nn.Module):
    forward_with_cfg = DiT.forward_with_cfg

    def __init__(self):
        super().__init__()
        self.x_embedder = nn.Linear(2, 2)

    def __call__(self, x, t, c, latent_history):
        return mx.broadcast_to(c.mean(axis=-1, keepdims=True), x.shape)


class TestMingTinyPrompt(unittest.TestCase):
    def test_structured_caption_order_and_eos(self):
        instruction = control_instruction("ip", ip="US_James")
        item = json.loads(instruction)["audio_sequence"][0]
        self.assertEqual(
            list(item),
            [
                "序号",
                "说话人",
                "方言",
                "情感",
                "风格",
                "语速",
                "基频",
                "音量",
                "BGM",
                "IP",
            ],
        )
        tokenizer = Tokenizer()
        ids, positions = build_prompt(
            tokenizer, TOKENS, "Hello", instruction=instruction
        )
        self.assertEqual(ids[-2:], [26, 21])
        self.assertEqual(ids[positions[0] - 1 : positions[0] + 2], [24, 22, 25])
        self.assertEqual(tokenizer.pieces[-1], instruction)
        rendered = "".join(tokenizer.pieces)
        self.assertTrue(rendered.startswith("<role>HUMAN</role>"))
        self.assertNotIn("SYSTEM", rendered)
        self.assertNotIn("<think>", rendered)

    def test_freeform_is_in_user_turn_and_has_no_caption_eos(self):
        instruction = control_instruction("freeform", instruct="Warm and calm.")
        tokenizer = Tokenizer()
        ids, _ = build_prompt(tokenizer, TOKENS, "Hello", instruction=instruction)
        rendered = "".join(tokenizer.pieces)
        self.assertLess(
            rendered.index("Speaking instruction:"), rendered.index("Text input:")
        )
        self.assertNotIn(26, ids)
        self.assertEqual(ids[-1], 21)
        self.assertEqual(
            instruction, "Speaking instruction: Speak in this style: Warm and calm."
        )

    def test_reference_and_podcast_continuation_slots(self):
        tokenizer = Tokenizer()
        ids, positions = build_prompt(
            tokenizer,
            TOKENS,
            " speaker_2:Hello\n",
            speakers=2,
            prompt_text=podcast_transcript(["One", "Two"]),
            prompt_steps=3,
            language="English",
        )
        self.assertEqual(len(positions), 2)
        self.assertEqual(ids[-4:], [21, 22, 22, 22])
        self.assertEqual(
            podcast_transcript(["One", "Two"]), " speaker_1:One\n speaker_2:Two\n"
        )
        self.assertIn("Target language: English.\n", tokenizer.pieces[0])
        validate_podcast("speaker_1:Hi\nspeaker_2:Hello", 2)
        for invalid in ("speaker_3:Hi", "Hello", "speaker_1:Hi"):
            with self.assertRaises(ValueError):
                validate_podcast(invalid, 2)

    def test_control_contract_rejects_conflicting_tasks(self):
        for task, controls in [
            ("seed", dict(emotion="happy")),
            ("emotion", dict(emotion="happy", speed="快速")),
            ("basic", dict(speed="slow", pitch="中", volume="中")),
            ("freeform", dict(instruct="calm", ip="US_James")),
        ]:
            with self.assertRaises(ValueError):
                control_instruction(task, **controls)
        value = json.loads(control_instruction("emotion", emotion="happy"))
        self.assertEqual(value["audio_sequence"][0]["情感"], "高兴")


class TestMingTinySampling(unittest.TestCase):
    def test_neutral_cli_pitch_does_not_become_a_style_control(self):
        model = Model.__new__(Model)
        nn.Module.__init__(model)
        model.tokenizer = Tokenizer()
        model.prepare_inputs = MagicMock(side_effect=RuntimeError("inputs prepared"))
        with self.assertRaisesRegex(RuntimeError, "inputs prepared"):
            next(model.generate("Hello", voice="US_James", pitch=1.0, speed=1.0))
        self.assertIsNotNone(model.prepare_inputs.call_args.kwargs["instruction"])
        with self.assertRaisesRegex(ValueError, "pitch control"):
            next(model.generate("Hello", pitch=1.2))

    def test_cfg_zero_one_and_two_follow_reference_euler(self):
        flow = FlowLoss(2, 4, dict(hidden_size=8, depth=1, num_heads=2))
        flow.cfm.model = ConstantDiT()
        for cfg, delta in ((0, 0), (1, 1), (2, 2)):
            mx.random.seed(42)
            initial = mx.random.normal((1, 2, 1)).transpose(0, 2, 1)
            mx.random.seed(42)
            # A single step excludes the terminal noise draw even at nonzero temperature.
            actual = flow.sample(
                mx.ones((1, 1, 4)),
                mx.zeros((1, 1, 2)),
                cfg=cfg,
                steps=1,
                sigma=10,
                temperature=1,
            )
            np.testing.assert_allclose(
                np.array(actual), np.array(initial + delta), atol=1e-6
            )
            self.assertEqual(actual.dtype, mx.float32)

    def test_cfg_formula_matches_upstream_with_nonzero_unconditional(self):
        class OffsetDiT(ConstantDiT):
            def __call__(self, x, t, c, latent_history):
                # cond (c=1) -> 3, uncond (c=0) -> 1
                return mx.broadcast_to(
                    1.0 + 2.0 * c.mean(axis=-1, keepdims=True), x.shape
                )

        flow = FlowLoss(2, 4, dict(hidden_size=8, depth=1, num_heads=2))
        flow.cfm.model = OffsetDiT()
        # uncond + cfg * (cond - uncond) = 1 + 2 * (3 - 1) = 5
        mx.random.seed(42)
        initial = mx.random.normal((1, 2, 1)).transpose(0, 2, 1)
        mx.random.seed(42)
        actual = flow.sample(
            mx.ones((1, 1, 4)),
            mx.zeros((1, 1, 2)),
            cfg=2.0,
            steps=1,
            sigma=0.0,
            temperature=0.0,
        )
        np.testing.assert_allclose(np.array(actual), np.array(initial + 5.0), atol=1e-6)

    def test_quantized_flow_x_embedder_keeps_floating_point_activations(self):
        seen_dtypes = []

        class RecordingDiT(nn.Module):
            forward_with_cfg = DiT.forward_with_cfg

            def __init__(self):
                super().__init__()
                linear = nn.Linear(32, 32)
                linear.weight = linear.weight.astype(mx.bfloat16)
                self.x_embedder = nn.QuantizedLinear.from_linear(
                    linear, group_size=32, bits=8
                )

            def __call__(self, x, t, c, latent_history):
                seen_dtypes.append((x.dtype, c.dtype, latent_history.dtype))
                return mx.zeros_like(x)

        flow = FlowLoss(32, 4, dict(hidden_size=32, depth=1, num_heads=2))
        flow.cfm.model = RecordingDiT()
        self.assertEqual(flow.cfm.model.x_embedder.weight.dtype, mx.uint32)
        self.assertEqual(flow.cfm.model.x_embedder.scales.dtype, mx.bfloat16)
        actual = flow.sample(
            mx.ones((1, 1, 4)),
            mx.zeros((1, 1, 32)),
            cfg=1.0,
            steps=1,
            sigma=0.0,
            temperature=0.0,
        )
        self.assertEqual(seen_dtypes, [(mx.bfloat16, mx.bfloat16, mx.bfloat16)])
        self.assertEqual(actual.dtype, mx.float32)

    def test_flow_sample_with_non_affine_quantized_x_embedder(self):
        flow = FlowLoss(64, 64, dict(hidden_size=64, depth=1, num_heads=2))
        flow.set_dtype(mx.bfloat16)
        linear = flow.cfm.model.x_embedder
        hidden = mx.ones((1, 1, 64), dtype=mx.bfloat16)
        history = mx.zeros_like(hidden)

        for mode in ("mxfp4", "mxfp8", "nvfp4"):
            with self.subTest(mode=mode):
                embedder = nn.QuantizedLinear.from_linear(linear, mode=mode)
                self.assertEqual(embedder.scales.dtype, mx.uint8)
                flow.cfm.model.x_embedder = embedder
                sample = flow.sample(hidden, history, steps=1)
                self.assertEqual(sample.dtype, mx.float32)
                self.assertTrue(mx.all(mx.isfinite(sample)).item())

    def test_bfloat16_vae_upsampling_matches_half_pixel_interpolation(self):
        decoder = SimpleNamespace(patch_size=3)
        x = mx.array([[[1, 3, 9]]], dtype=mx.bfloat16)
        actual = Decoder._linear_upsample_1d(decoder, x)
        self.assertEqual(actual.dtype, mx.bfloat16)
        position = (np.arange(9) + 0.5) / 3 - 0.5
        expected = np.interp(position, np.arange(3), [1, 3, 9])[None, None]
        expected_bf16 = np.array(
            mx.array(expected, dtype=mx.bfloat16).astype(mx.float32)
        )
        np.testing.assert_allclose(
            np.array(actual.astype(mx.float32)), expected_bf16, atol=1e-6
        )
        singleton = Decoder._linear_upsample_1d(decoder, x[..., :1])
        self.assertEqual(singleton.dtype, mx.bfloat16)
        np.testing.assert_array_equal(
            np.array(singleton.astype(mx.float32)), [[[1, 1, 1]]]
        )

        x_f32 = mx.array([[[1, 3, 9]]], dtype=mx.float32)
        actual_f32 = Decoder._linear_upsample_1d(decoder, x_f32)
        self.assertEqual(actual_f32.dtype, mx.float32)
        np.testing.assert_allclose(np.array(actual_f32), expected, atol=1e-6)

    def test_vae_decoder_preserves_bfloat16_activations_after_upsampling(self):
        seen_dtypes = []
        backbone = dict(
            model_type="qwen2",
            rms_norm_eps=1e-6,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=32,
        )
        decoder = Decoder(
            decoder_args=backbone, output_dim=4, latent_dim=2, patch_size=2
        )
        decoder.set_dtype(mx.bfloat16)
        orig_decoder = decoder.decoder

        def record_decoder(dummy, cache=None, input_embeddings=None):
            seen_dtypes.append(input_embeddings.dtype)
            return orig_decoder(dummy, cache=cache, input_embeddings=input_embeddings)

        record_decoder.layers = orig_decoder.layers
        decoder.decoder = record_decoder
        latents = mx.ones((1, 2, 2), dtype=mx.bfloat16)
        waveform, _, _ = decoder.low_level_reconstruct(latents, use_cache=False)
        self.assertEqual(seen_dtypes, [mx.bfloat16])
        self.assertEqual(waveform.dtype, mx.float32)

        seen_dtypes.clear()
        _, state, kv = decoder.low_level_reconstruct(
            latents[:, :1, :], use_cache=True, last_chunk=False
        )
        waveform_stream, _, _ = decoder.low_level_reconstruct(
            latents[:, 1:, :],
            past_key_values=kv,
            use_cache=True,
            stream_state=state,
            last_chunk=True,
        )
        self.assertEqual(seen_dtypes, [mx.bfloat16])
        self.assertEqual(waveform_stream.dtype, mx.float32)

    def test_freeform_uses_supplied_embedding_and_rejects_extra_speakers(self):
        model = Model.__new__(Model)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(llm_config=tiny_text_config(), tts_config=TOKENS)
        model.model = SimpleNamespace(
            model=SimpleNamespace(
                word_embeddings=lambda ids: mx.zeros((*ids.shape, 16))
            )
        )
        model.spk_head = nn.Linear(192, 16)
        model.tokenizer = Tokenizer()
        model._speaker_embeddings = MagicMock(return_value=mx.full((1, 16), 7.0))
        ids, embeds, latent = model.prepare_inputs(
            "Hello",
            task="freeform",
            instruction="Speaking instruction: Calm",
            spk_emb=mx.ones(192),
        )
        model._speaker_embeddings.assert_called_once()
        self.assertTrue(bool(mx.any(embeds == 7)))
        self.assertIsNone(latent)
        model._speaker_embeddings.return_value = mx.zeros((2, 16))
        with self.assertRaisesRegex(ValueError, "speaker count"):
            model.prepare_inputs(
                "Hello",
                task="freeform",
                instruction="Speaking instruction: Calm",
                spk_emb=mx.ones((2, 192)),
            )

    def test_conversion_copies_only_runtime_assets(self):
        with tempfile.TemporaryDirectory() as directory:
            source, dest = Path(directory) / "source", Path(directory) / "output"
            source.mkdir()
            dest.mkdir()
            for name in (
                "config.json",
                "tokenizer.json",
                "campplus.onnx",
                "model.safetensors",
                "modeling.py",
                "requirements.txt",
            ):
                (source / name).write_text("fixture")
            speaker = source / "speaker_encoder/campplus.safetensors"
            speaker.parent.mkdir()
            speaker.write_text("fixture")
            copy_supporting_files(source, dest)
            self.assertEqual(
                {str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file()},
                {"tokenizer.json", "speaker_encoder/campplus.safetensors"},
            )


class TestMingTinySeed(unittest.TestCase):
    @staticmethod
    def make_model():
        # Exercise real generation, prompt preparation and FlowLoss sampling without
        # loading checkpoints. Only the backbone, VAE and speaker boundary are tiny.
        class Backbone:
            @staticmethod
            def word_embeddings(ids):
                return mx.zeros((*ids.shape, 4))

            def __call__(self, inputs_embeds, cache):
                return mx.zeros((1, 1, 4))

        class Audio:
            sample_rate = 16000
            patch_size = 1
            config = {"enc_kwargs": {"hop_size": 1}}
            decoder = SimpleNamespace(fc1=SimpleNamespace(weight=mx.zeros(1)))

            def __init__(self):
                self.references = []

            def encode_latent(self, waveform, length):
                latent = mx.random.normal((1, 1, 2))
                self.references.append(np.array(latent))
                return latent, mx.array([1])

            @staticmethod
            def decode(latents, **kwargs):
                return latents.reshape(1, -1), None, None

        model = Model.__new__(Model)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(
            llm_config=SimpleNamespace(hidden_size=4, max_position_embeddings=4096),
            tts_config={**TOKENS, "maximum_decode_steps": 1, "minimum_decode_steps": 1},
            model_path="unused-no-checkpoint",
        )
        model.model = SimpleNamespace(model=Backbone(), make_cache=lambda: [])
        model.audio = Audio()
        model.spk_head = nn.Linear(192, 4)
        model.stop_head = lambda hidden: mx.array([[[0.0, 1.0]]])
        model.linear_proj_audio = lambda latents: mx.zeros((1, 1, 4))
        model.flowloss = FlowLoss(2, 4, dict(hidden_size=8, depth=1, num_heads=2))
        model.flowloss.cfm.model = ConstantDiT()
        model.latent_dim = 2
        model.patch_size = model.history_size = 1
        model.tokenizer = Tokenizer()
        model._speaker_encoder = None
        return model

    class Encoder:
        def __init__(self, path, resampling_method="default"):
            # MLX initializers advance the actual global stream, just as CAMPPlus
            # does before its parameters are replaced by checkpoint weights.
            self.layer = nn.Linear(2, 2)
            mx.eval(self.layer.parameters())

        def __call__(self, reference, sample_rate):
            return mx.ones((1, 192))

    @staticmethod
    def generate(model, **kwargs):
        return np.array(next(model.generate("Hello", ddpm_steps=1, **kwargs)).audio)

    def test_first_clone_matches_warm_clone_including_reference_latents(self):
        model = self.make_model()
        with patch(
            "mlx_audio.tts.models.lingv3_tts.lingv3_tts.SpeakerEncoder",
            side_effect=self.Encoder,
        ) as encoder:
            outputs = [
                self.generate(model, ref_audio=mx.zeros(64), ref_text="Hi", seed=42)
                for _ in range(3)
            ]
        encoder.assert_called_once()
        for output, reference in zip(outputs[1:], model.audio.references[1:]):
            np.testing.assert_array_equal(outputs[0], output)
            np.testing.assert_array_equal(model.audio.references[0], reference)

    def test_cli_transcribes_and_passes_original_reference_for_cloning(self):
        model = self.make_model()
        model.audio.sample_rate = 44100
        model._speaker_encoder = MagicMock(return_value=mx.zeros((1, 192)))
        stt = MagicMock()
        stt.generate.return_value = SimpleNamespace(text="Hello")
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "reference.wav")
            audio_write(path, np.zeros(1600, dtype=np.int16), 16000)
            self.assertTrue(
                generate_audio(
                    "Hi",
                    model=model,
                    ref_audio=path,
                    stt_model=stt,
                    ddpm_steps=1,
                    output_path=directory,
                    verbose=False,
                )
            )
        stt.generate.assert_called_once_with(path)
        model._speaker_encoder.assert_called_once_with(path, 44100)
        self.assertEqual(len(model.audio.references), 1)

    def test_supplied_embedding_preserves_seeded_reference_and_flow_draws(self):
        model = self.make_model()
        mx.random.seed(42)
        reference = np.array(mx.random.normal((1, 1, 2)))
        expected = np.array(mx.random.normal((1, 2, 1))).reshape(-1)
        with patch(
            "mlx_audio.tts.models.lingv3_tts.lingv3_tts.SpeakerEncoder",
            side_effect=AssertionError("must not initialize speaker encoder"),
        ):
            actual = self.generate(
                model,
                ref_audio=mx.zeros(64),
                ref_text="Hi",
                spk_emb=mx.ones(192),
                seed=42,
            )
        np.testing.assert_array_equal(model.audio.references[0], reference)
        np.testing.assert_array_equal(actual, expected)

    def test_builtin_voice_preserves_seeded_flow_draw(self):
        model = self.make_model()
        mx.random.seed(42)
        expected = np.array(mx.random.normal((1, 2, 1))).reshape(-1)
        with patch(
            "mlx_audio.tts.models.lingv3_tts.lingv3_tts.SpeakerEncoder",
            side_effect=AssertionError("must not initialize speaker encoder"),
        ):
            actual = self.generate(model, task="ip", seed=42)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(model.audio.references, [])

    def test_no_seed_keeps_advancing_the_global_stream(self):
        model = self.make_model()
        with (
            patch(
                "mlx_audio.tts.models.lingv3_tts.lingv3_tts.SpeakerEncoder",
                side_effect=self.Encoder,
            ),
            patch.object(mx.random, "seed", wraps=mx.random.seed) as seed,
        ):
            first = self.generate(model, ref_audio=mx.zeros(64), ref_text="Hi")
            second = self.generate(model, ref_audio=mx.zeros(64), ref_text="Hi")
        seed.assert_not_called()
        self.assertFalse(np.array_equal(first, second))


class TestMingTinyPosterior(unittest.TestCase):
    @staticmethod
    def encoder_output(dtype):
        mean = mx.array([[[0.1, -0.2], [0.3, 0.4], [-0.5, 0.6]]], dtype=dtype)
        scale = mx.array([[[-9, 0], [20, -30], [1000, -1000]]], dtype=dtype)
        return mean, scale, mx.concatenate([mean, scale], axis=-1)

    @staticmethod
    def make_vae(cls, output, patch_size=2):
        vae = cls.__new__(cls)
        nn.Module.__init__(vae)
        vae.config = {"enc_kwargs": {"input_dim": 2}}
        vae.patch_size = patch_size
        vae.encoder = MagicMock(return_value=output)
        return vae

    def test_tiny_softplus_posterior_preserves_noise_dtype_shape_and_rng(self):
        for dtype, tolerance in (
            (mx.float32, 1e-6),
            (mx.float16, 0.002),
            (mx.bfloat16, 0.02),
        ):
            with self.subTest(dtype=dtype):
                mean, scale, output = self.encoder_output(dtype)
                vae = self.make_vae(TinyAudioVAE, output)
                mx.random.seed(42)
                noise = mx.random.normal((1, 2, 3), dtype=dtype)
                following = np.array(mx.random.normal((4,)))
                # Independent NumPy softplus oracle, using the upstream scale
                # parameterization and the exact same native MLX noise tensor.
                std = (
                    mx.array(
                        np.logaddexp(np.array(scale.astype(mx.float32)), 0), dtype=dtype
                    )
                    + 1e-4
                )
                expected = mean + std * noise.transpose(0, 2, 1)
                mx.random.seed(42)
                with patch.object(mx.random, "normal", wraps=mx.random.normal) as draw:
                    latent, frames = vae.encode_latent(mx.zeros((1, 9)), mx.array([9]))
                draw.assert_called_once_with((1, 2, 3), dtype=dtype)
                self.assertEqual(latent.shape, (1, 3, 2))
                self.assertEqual(latent.dtype, dtype)
                self.assertEqual(frames.dtype, mx.int32)
                np.testing.assert_array_equal(np.array(frames), [3])
                np.testing.assert_allclose(
                    np.array(latent.astype(mx.float32)),
                    np.array(expected.astype(mx.float32)),
                    rtol=tolerance,
                    atol=tolerance,
                )
                np.testing.assert_array_equal(
                    np.array(mx.random.normal((4,))), following
                )

    def test_shared_vae_retains_log_variance_and_unpatched_frame_counts(self):
        mean, scale, output = self.encoder_output(mx.float32)
        vae = self.make_vae(SharedAudioVAE, output, patch_size=-1)
        mx.random.seed(42)
        noise = mx.random.normal((1, 2, 3))
        expected = mean + mx.exp(0.5 * mx.clip(scale, -30, 20)) * noise.transpose(
            0, 2, 1
        )
        mx.random.seed(42)
        latent, frames = vae.encode_latent(mx.zeros((1, 9)), mx.array([9]))
        np.testing.assert_array_equal(np.array(latent), np.array(expected))
        np.testing.assert_array_equal(np.array(frames), [5])
        tiny = self.make_vae(TinyAudioVAE, output, patch_size=-1)
        _, frames = tiny.encode_latent(mx.zeros((1, 9)), mx.array([9]))
        np.testing.assert_array_equal(np.array(frames), [5])

    def test_tiny_model_routes_reference_latents_through_its_vae(self):
        backbone = dict(
            model_type="qwen2",
            rms_norm_eps=1e-6,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            vocab_size=32,
        )
        audio_config = dict(
            sample_rate=16000,
            patch_size=2,
            enc_kwargs=dict(backbone=backbone, input_dim=2, hop_size=2, latent_dim=2),
            dec_kwargs=dict(backbone=backbone, output_dim=2, latent_dim=2),
        )
        config = SimpleNamespace(
            llm_config=tiny_text_config(),
            audio_config=audio_config,
            tts_config={**TOKENS, "latent_dim": 2},
            aggregator_config=dict(hidden_size=8, depth=1, num_heads=2),
            flow_config=dict(hidden_size=8, depth=1, num_heads=2),
        )
        model = Model(config)
        self.assertIsInstance(model.audio, TinyAudioVAE)
        shared = SharedAudioVAE(audio_config)
        shapes = lambda vae: [
            (name, value.shape) for name, value in tree_flatten(vae.parameters())
        ]
        self.assertEqual(shapes(model.audio), shapes(shared))
        model.tokenizer = Tokenizer()
        mean, scale, output = self.encoder_output(mx.float32)
        model.audio.encoder = MagicMock(return_value=output)
        mx.random.seed(42)
        noise = mx.random.normal((1, 2, 3))
        expected = mean + (
            mx.logaddexp(scale, mx.zeros_like(scale)) + 1e-4
        ) * noise.transpose(0, 2, 1)
        mx.random.seed(42)
        _, _, latent = model.prepare_inputs(
            "Hello",
            task="seed",
            instruction="test",
            ref_audio=mx.zeros(8),
            ref_text="Hi",
            spk_emb=mx.ones(192),
        )
        np.testing.assert_allclose(
            np.array(latent), np.array(expected), rtol=1e-6, atol=1e-6
        )


def _broadband_pcm16(length):
    n = np.arange(length, dtype=np.int64)
    return (((20077 * n + 12345) % 65536 - 32768) // 2).astype(np.int16)


# torchaudio.functional.resample default (sinc_interp_hann) slices of
# _broadband_pcm16 normalized by 32768, generated with torchaudio 2.11.1.
_TORCHAUDIO = {
    (44100, 16000): {
        0: [-0.082759038, -0.017633196, -0.1743595, 0.0754463]
        + [0.076977268, -0.024094885, -0.092664286, -0.15198404],
        8000: [0.027641429, 0.0053638467, -0.13656107, 0.10541631]
        + [0.11163074, 0.0088024847, -0.059261736, -0.12216668],
        15992: [0.014496404, -0.066874608, -0.10464117, 0.15661669]
        + [0.032460749, 0.0040130122, -0.14639047, -0.0226514],
    },
    (24000, 44100): {
        0: [-0.3124536, -0.26289582, 0.057013802, 0.33267578]
        + [0.21019574, -0.2145849, -0.45767376, -0.23625268],
        22050: [-0.10241915, 0.24699874, 0.1503104, -0.2861428]
        + [-0.50669473, -0.32454976, -0.09407796, 0.056055073],
        44092: [-0.29820392, -0.054025523, 0.094888031, 0.33238149]
        + [0.51411211, 0.26781473, -0.15338641, -0.21401054],
    },
}


class TestMingTinyReferenceResampling(unittest.TestCase):
    """Clone references resample like torchaudio's default, not kaiser_best."""

    @staticmethod
    def _tone(sample_rate):
        t = np.arange(sample_rate, dtype=np.float32) / sample_rate
        return 0.5 * np.sin(2 * np.pi * 440 * t) + 0.1 * np.sin(2 * np.pi * 7000 * t)

    def test_reference_waveform_file_resamples_like_torchaudio(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.wav"
            audio_write(path, _broadband_pcm16(24000), 24000)
            stub = SimpleNamespace(sample_rate=44100)
            waveform = np.array(Model._reference_waveform(stub, path))
        self.assertEqual(waveform.shape, (44100,))
        for start, values in _TORCHAUDIO[24000, 44100].items():
            np.testing.assert_allclose(waveform[start : start + 8], values, atol=1e-5)

    def test_speaker_encoder_resamples_both_input_kinds_like_torchaudio(self):
        encoder = object.__new__(SpeakerEncoder)
        encoder.resampling_method = "sinc_interp_hann"
        encoder.model = lambda features: mx.zeros((1, 192))
        recorded = []

        def recording_fbank(waveform, *args, **kwargs):
            recorded.append(np.array(waveform))
            return compute_fbank_kaldi(waveform, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reference.wav"
            samples = _broadband_pcm16(44100)
            audio_write(path, samples, 44100)
            with patch(
                "mlx_audio.tts.models.lingv3_tts.speaker.compute_fbank_kaldi",
                new=recording_fbank,
            ):
                encoder(path)
                encoder(samples.astype(np.float32) / 32768, 44100)
        self.assertEqual(len(recorded), 2)
        for waveform in recorded:
            self.assertEqual(waveform.shape, (16000,))
            for start, values in _TORCHAUDIO[44100, 16000].items():
                np.testing.assert_allclose(
                    waveform[start : start + 8], values, atol=1e-5
                )

    def test_default_encoder_resamples_array_references_with_kaiser_best(self):
        """Ming v3 Audio shares this encoder and keeps the default resampler."""
        encoder = object.__new__(SpeakerEncoder)
        encoder.resampling_method = "default"
        encoder.model = lambda features: mx.zeros((1, 192))
        recorded = []

        def recording_fbank(waveform, *args, **kwargs):
            recorded.append(np.array(waveform))
            return compute_fbank_kaldi(waveform, *args, **kwargs)

        with patch(
            "mlx_audio.tts.models.lingv3_tts.speaker.compute_fbank_kaldi",
            new=recording_fbank,
        ):
            encoder(self._tone(44100), 44100)
        self.assertEqual(len(recorded), 1)
        expected = resample_audio(self._tone(44100), 44100, 16000)
        np.testing.assert_allclose(recorded[0], expected, atol=1e-6)

    def test_speaker_embeddings_wires_sinc_resampling_into_the_encoder(self):
        """Only Ming Tiny's own call site opts into torchaudio-like resampling."""

        class SpkHead:
            weight = SimpleNamespace(dtype=mx.float32)

            def __call__(self, embedding):
                return embedding

        stub = SimpleNamespace(
            _speaker_encoder=None,
            config=SimpleNamespace(model_path="/tmp/x"),
            sample_rate=44100,
            spk_head=SpkHead(),
        )
        with patch(
            "mlx_audio.tts.models.lingv3_tts.lingv3_tts.SpeakerEncoder"
        ) as encoder_cls:
            encoder_cls.return_value.return_value = mx.zeros((1, 192))
            embedding = Model._speaker_embeddings(
                stub, [np.zeros(44100, np.float32)], None
            )
        encoder_cls.assert_called_once()
        self.assertEqual(
            encoder_cls.call_args.kwargs["resampling_method"], "sinc_interp_hann"
        )
        self.assertEqual(embedding.shape, (1, 192))


if __name__ == "__main__":
    unittest.main()
