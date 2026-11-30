"""Tests for HunyuanVideo-Foley (no weights needed)."""

import importlib.util
import math
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np


class TestSampler(unittest.TestCase):
    def test_sigmas_run_from_noise_to_data(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.hunyuanvideo_foley import sigmas

        s = sigmas(50)
        self.assertEqual(len(s), 51)
        self.assertAlmostEqual(s[0], 1.0)
        self.assertAlmostEqual(s[-1], 0.0)
        self.assertTrue(all(a > b for a, b in zip(s, s[1:])))

    def test_constant_velocity_is_integrated_exactly(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.hunyuanvideo_foley import sample

        noise = mx.random.normal((1, 4, 10), key=mx.random.key(0))
        x0 = noise.astype(mx.bfloat16).astype(mx.float32)
        v = mx.full(noise.shape, 0.5)
        for solver in ("euler", "ab2"):
            out = sample(lambda x, t, g: v, noise, 12, 1.0, solver=solver)
            self.assertTrue(mx.allclose(out, x0 - v, atol=1e-5).item(), solver)

    def test_cfg_until_limits_guided_steps(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.hunyuanvideo_foley import sample

        calls = []

        def model_fn(x, t, guided):
            calls.append(guided)
            return mx.zeros_like(x)

        sample(model_fn, mx.zeros((1, 2, 3)), 30, 4.5, cfg_until=0.8)
        self.assertEqual(sum(calls), 24)
        self.assertEqual(calls[:24], [True] * 24)
        calls.clear()
        sample(model_fn, mx.zeros((1, 2, 3)), 10, 1.0)  # guidance off
        self.assertEqual(sum(calls), 0)

    def test_unknown_solver_is_rejected(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.hunyuanvideo_foley import sample

        with self.assertRaises(ValueError):
            sample(lambda x, t, g: x, mx.zeros((1, 1, 1)), 2, 1.0, solver="rk4")


class TestWindows(unittest.TestCase):
    def test_short_video_is_one_window(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.video import windows

        self.assertEqual(windows(8.0), [(0.0, 8.0)])
        self.assertEqual(windows(15.0), [(0.0, 15.0)])

    def test_long_video_windows_cover_and_overlap(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.video import (
            OVERLAP_SECONDS,
            WINDOW_SECONDS,
            windows,
        )

        for seconds in (15.5, 29.0, 61.3):
            spans = windows(seconds)
            self.assertGreater(len(spans), 1)
            self.assertEqual(spans[0][0], 0.0)
            self.assertAlmostEqual(spans[-1][0] + spans[-1][1], seconds, places=2)
            for (s0, l0), (s1, _) in zip(spans, spans[1:]):
                self.assertLessEqual(l0, WINDOW_SECONDS)
                self.assertAlmostEqual(s0 + l0 - s1, OVERLAP_SECONDS, places=2)

    def test_join_keeps_length_and_untouched_regions(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.video import join, windows

        sr = 100
        spans = windows(29.0)
        pieces = [np.ones(int(round(l * sr)), dtype=np.float32) for _, l in spans]
        out = join(pieces, [s for s, _ in spans], 29.0, sr)
        self.assertEqual(out.shape, (2900,))
        self.assertTrue(np.allclose(out[: 10 * sr], 1.0))
        self.assertTrue(np.allclose(out[-10 * sr :], 1.0))


class TestVideoPreprocessing(unittest.TestCase):
    def test_frame_preprocessing_shapes_and_range(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.video import (
            siglip_preprocess,
            sync_preprocess,
        )

        rgb = np.random.default_rng(0).integers(0, 256, (360, 640, 3), dtype=np.uint8)
        a, b = siglip_preprocess(rgb), sync_preprocess(rgb)
        self.assertEqual(a.shape, (512, 512, 3))
        self.assertEqual(b.shape, (224, 224, 3))
        for x in (a, b):
            self.assertGreaterEqual(x.min(), -1.0)
            self.assertLessEqual(x.max(), 1.0)
        self.assertEqual(sync_preprocess(rgb.transpose(1, 0, 2)).shape, (224, 224, 3))

    def test_sync_segments(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.video import sync_segments

        frames = np.zeros((200, 2, 2, 3), dtype=np.float32)  # 8 s at 25 fps
        self.assertEqual(sync_segments(frames).shape, (24, 16, 2, 2, 3))
        with self.assertRaises(ValueError):
            sync_segments(frames[:10])


class TestGenerator(unittest.TestCase):
    def tiny(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.generator import (
            FoleyConfig,
            HunyuanVideoFoley,
        )

        cfg = FoleyConfig.from_dict(
            {
                "depth_triple_blocks": 1,
                "depth_single_blocks": 1,
                "hidden_size": 64,
                "num_heads": 2,
                "audio_vae_latent_dim": 8,
                "condition_dim": 16,
                "clip_dim": 16,
                "sync_feat_dim": 16,
                "unknown_key": 1,
            }
        )
        return HunyuanVideoFoley(cfg)

    def test_forward_shape(self):
        g = self.tiny()
        x = mx.random.normal((2, 8, 25))
        t = mx.array([1000.0, 500.0])
        v = g(x, t, mx.zeros((2, 8, 16)), mx.zeros((2, 7, 16)), mx.zeros((2, 24, 16)))
        self.assertEqual(v.shape, (2, 8, 25))
        self.assertEqual(v.dtype, mx.float32)

    def test_conv1d_matches_convolution(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.generator import Conv1d

        conv = Conv1d(4, 6, 3, padding=1)
        # Small dyadic values keep products and sums exactly representable on
        # both CPU and Metal, so this checks the kernel layout on either device.
        rng = np.random.default_rng(42)

        def values(shape):
            return mx.array(rng.integers(-4, 5, size=shape).astype(np.float32) / 8)

        conv.weight = values(conv.weight.shape)
        conv.bias = values(conv.bias.shape)
        x = values((1, 9, 4))
        kernel = conv.weight.reshape(6, 3, 4)  # [out, k, in]
        ref = mx.conv1d(x, kernel, padding=1) + conv.bias
        self.assertTrue(mx.array_equal(conv(x), ref).item())

    def test_conv1d_quantizes(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.generator import (
            Conv1d,
            QuantizedConv1d,
        )

        conv = Conv1d(64, 64, 3, padding=1)
        q = conv.to_quantized(group_size=64, bits=8)
        self.assertIsInstance(q, QuantizedConv1d)
        x = mx.random.normal((1, 5, 64))
        err = mx.abs(q(x) - conv(x)).max() / mx.abs(conv(x)).max()
        self.assertLess(err.item(), 0.05)


class TestDecoder(unittest.TestCase):
    def test_upsampling(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.dac import DACDecoder

        dec = DACDecoder(latent_dim=8, decoder_dim=32, decoder_rates=(2, 3))
        y = dec(mx.random.normal((1, 8, 10)))
        self.assertEqual(y.shape, (1, 1, 60))
        self.assertLessEqual(mx.abs(y).max().item(), 1.0)

    def test_chunked_decode_matches_full_pass(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.dac import DACDecoder

        # Different convolution shapes can select different reduced-precision
        # Metal kernels. Use CPU to isolate chunk boundaries from kernel rounding.
        with mx.stream(mx.cpu):
            dec = DACDecoder(latent_dim=8, decoder_dim=32, decoder_rates=(2, 3))
            z = mx.random.normal((1, 8, 129), key=mx.random.key(2))
            full = dec(z)
            self.assertGreater(mx.abs(full).max().item(), 0.0)
            chunked = dec.decode(z, chunk=10)
            self.assertEqual(chunked.shape, full.shape)
            self.assertTrue(mx.allclose(chunked, full, atol=1e-5).item())


class TestLoading(unittest.TestCase):
    def test_decoder_config(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley import Model, ModelConfig

        config = ModelConfig.from_dict(
            {
                "decoder_dim": 16,
                "decoder_rates": [12, 10, 8],
                "generator": {
                    "audio_vae_latent_dim": 4,
                    "hidden_size": 16,
                    "depth_triple_blocks": 0,
                    "depth_single_blocks": 0,
                },
            }
        )
        model = Model(config)
        self.assertEqual(model.dac.decoder.model[0].weight.shape, (16, 7, 4))
        self.assertEqual(model.dac.hop_length, 960)
        with self.assertRaisesRegex(ValueError, "50 Hz"):
            ModelConfig.from_dict({"decoder_rates": [2, 3]})

    def test_component_weights_load_under_prefixes(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley import load_runtime_weights

        with tempfile.TemporaryDirectory() as d:
            files = {
                "model-00000.safetensors": "a.weight",
                "model-00001.safetensors": "b.weight",
                "dac_decoder.safetensors": "decoder.x",
                "clap_text.safetensors": "encoder.y",
                "siglip2_vision.safetensors": "head.z",
                "synchformer_visual.safetensors": "blocks.0.w",
            }
            for name, key in files.items():
                mx.save_safetensors(str(Path(d) / name), {key: mx.zeros((2,))})
            weights = load_runtime_weights(Path(d))
        self.assertEqual(
            sorted(weights),
            [
                "clap.encoder.y",
                "dac.decoder.x",
                "generator.a.weight",
                "generator.b.weight",
                "siglip.head.z",
                "sync.blocks.0.w",
            ],
        )

    def test_missing_component_is_an_error(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley import load_runtime_weights

        with tempfile.TemporaryDirectory() as d:
            mx.save_safetensors(
                str(Path(d) / "model-0.safetensors"), {"a": mx.zeros(1)}
            )
            with self.assertRaises(FileNotFoundError):
                load_runtime_weights(Path(d))

    def test_only_generator_is_quantized(self):
        from mlx_audio.v2a.models.hunyuanvideo_foley.hunyuanvideo_foley import Model

        pred = Model.model_quant_predicate
        layer = nn.Linear(64, 64)
        self.assertTrue(pred(None, "generator.triple_blocks.0.audio_mod.linear", layer))
        self.assertFalse(pred(None, "generator.time_in.mlp.0", layer))
        self.assertFalse(pred(None, "generator.final_layer.linear", layer))
        self.assertFalse(pred(None, "siglip.encoder.layers.0.mlp.fc1", layer))
        self.assertFalse(pred(None, "clap.embeddings.word_embeddings", layer))


class TestRegistry(unittest.TestCase):
    def test_classified_as_video_to_audio(self):
        from mlx_audio.registry import SUPPORTED_MODEL_TYPES, classify_model

        self.assertIn("v2a", SUPPORTED_MODEL_TYPES)
        self.assertEqual(
            classify_model(
                "hunyuanvideo_foley", "mlx-community/HunyuanVideo-Foley-XXL-mlx-8bit"
            ),
            "v2a",
        )


class TestCLI(unittest.TestCase):
    def test_parser_defaults_and_fast(self):
        from mlx_audio.v2a.generate import configure_parser

        args = configure_parser().parse_args(["--model", "m", "--video", "v.mp4"])
        self.assertEqual((args.steps, args.solver, args.cfg_until), (50, "euler", 1.0))
        args = configure_parser().parse_args(
            ["--model", "m", "--video", "v.mp4", "--fast", "--mux", "out.mp4"]
        )
        self.assertTrue(args.fast)
        self.assertEqual(args.mux, Path("out.mp4"))


def _write_test_video(path, seconds=2.0, fps=25, size=(64, 48), pts=None):
    import av

    with av.open(str(path), "w") as out:
        codec = "mpeg2video" if path.suffix == ".ts" else "mpeg4"
        stream = out.add_stream(codec, rate=fps)
        stream.width, stream.height = size
        stream.pix_fmt = "yuv420p"
        if pts is None:
            pts = range(int(seconds * fps))
        for i, timestamp in enumerate(pts):
            img = np.full((size[1], size[0], 3), (i * 5) % 256, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(img, format="rgb24")
            frame.pts = timestamp
            frame.time_base = Fraction(1, fps)
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)


@unittest.skipUnless(importlib.util.find_spec("av"), "PyAV not installed")
class TestVideoIO(unittest.TestCase):
    def test_read_frames_and_mux(self):
        import av

        from mlx_audio.v2a.generate import mux
        from mlx_audio.v2a.models.hunyuanvideo_foley.video import duration, read_frames

        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "in.mp4", Path(d) / "out.mp4"
            _write_test_video(src)
            self.assertAlmostEqual(duration(str(src)), 2.0, places=1)
            siglip, sync = read_frames(str(src), 0.0, 2.0)
            self.assertEqual(siglip.shape, (16, 512, 512, 3))
            self.assertEqual(sync.shape, (50, 224, 224, 3))
            siglip, sync = read_frames(str(src), 1.0, 1.0)
            self.assertEqual(len(siglip), 8)
            self.assertEqual(len(sync), 25)

            tone = 0.1 * np.sin(np.arange(96000) / 48000 * 2 * np.pi * 440)
            mux(src, tone.astype(np.float32), 48000, dst)
            with av.open(str(dst)) as c:
                self.assertEqual(len(c.streams.video), 1)
                self.assertEqual(len(c.streams.audio), 1)
                self.assertEqual(c.streams.audio[0].sample_rate, 48000)

            original = dst.read_bytes()
            with self.assertRaises(ValueError):
                mux(src, np.zeros((1024, 2)), 48000, dst)
            self.assertEqual(dst.read_bytes(), original)

    def test_input_and_output_aliases_are_rejected_before_writing(self):
        from mlx_audio.v2a.generate import generate_audio, mux

        with tempfile.TemporaryDirectory() as d:
            src, wav = Path(d) / "in.mp4", Path(d) / "audio.wav"
            original = b"source video"
            src.write_bytes(original)
            symlink, hardlink = Path(d) / "link.mp4", Path(d) / "hard.mp4"
            symlink.symlink_to(src)
            hardlink.hardlink_to(src)
            model = Mock()
            for alias in (src, symlink, hardlink):
                with (
                    self.subTest(alias=alias),
                    self.assertRaisesRegex(ValueError, "different files"),
                ):
                    generate_audio(src, model, output_path=wav, mux_path=alias)
                with self.assertRaisesRegex(ValueError, "different files"):
                    mux(src, np.zeros(16), 48000, alias)
            for audio, picture in ((src, None), (wav, wav)):
                with self.assertRaisesRegex(ValueError, "different files"):
                    generate_audio(src, model, output_path=audio, mux_path=picture)
            model.generate.assert_not_called()
            self.assertEqual(src.read_bytes(), original)
            self.assertFalse(wav.exists())

    def test_sampling_uses_presentation_intervals(self):
        import av

        from mlx_audio.v2a.models.hunyuanvideo_foley import video

        with tempfile.TemporaryDirectory() as d:
            # Nonzero stream origin, low frame rate, and variable frame durations.
            cases = [
                ("origin.ts", 25, range(36, 111), [(0, 2), (2.12, 0.64)]),
                ("slow.mp4", 1, [0, 1], [(0, 2), (0.75, 1.25)]),
                ("variable.mp4", 4, [0, 1, 6, 8], [(0, 2.25), (0.125, 1.5)]),
            ]
            for name, fps, pts, windows in cases:
                src = Path(d) / name
                _write_test_video(src, fps=fps, pts=pts)
                with av.open(str(src)) as c:
                    stream = c.streams.video[0]
                    origin = stream.start_time * stream.time_base
                    if name == "origin.ts":
                        self.assertGreater(origin, 0)
                    frames = list(c.decode(stream))
                    times = [f.pts * f.time_base - origin for f in frames]
                    colors = np.array(
                        [f.to_ndarray(format="rgb24")[0, 0] for f in frames]
                    )

                def first_pixel(rgb):
                    return rgb[0, 0].copy()

                with (
                    patch.object(video, "siglip_preprocess", first_pixel),
                    patch.object(video, "sync_preprocess", first_pixel),
                ):
                    for start, length in windows:
                        with self.subTest(name=name, start=start):
                            siglip, sync = video.read_frames(str(src), start, length)
                            for rate, actual in ((8, siglip), (25, sync)):
                                sample_times = [
                                    Fraction(str(start)) + Fraction(i, rate)
                                    for i in range(
                                        math.ceil(Fraction(str(length)) * rate)
                                    )
                                ]
                                indices = (
                                    np.searchsorted(times, sample_times, side="right")
                                    - 1
                                )
                                np.testing.assert_array_equal(actual, colors[indices])

    def test_mux_places_excerpt_on_full_video_timeline(self):
        import av

        from mlx_audio.v2a.generate import generate_audio

        with tempfile.TemporaryDirectory() as d:
            src, dst, wav = (
                Path(d) / name for name in ("in.ts", "out.mp4", "foley.wav")
            )
            _write_test_video(src, pts=range(36, 111))
            sr, start = 48000, 0.8
            tone = (0.3 * np.sin(np.arange(sr) * 2 * np.pi * 440 / sr)).astype(
                np.float32
            )
            model = Mock()
            model.generate.return_value = [SimpleNamespace(audio=tone, sample_rate=sr)]
            generate_audio(
                src,
                model,
                output_path=wav,
                mux_path=dst,
                start=start,
                duration=1,
                verbose=False,
            )

            with av.open(str(wav)) as c:
                self.assertEqual(sum(f.samples for f in c.decode(audio=0)), sr)
            with av.open(str(dst)) as c:
                picture = list(c.decode(video=0))
                self.assertEqual(len(picture), 75)
                self.assertEqual(picture[0].time, 0)
                self.assertAlmostEqual(picture[-1].time, 74 / 25)
            with av.open(str(dst)) as c:
                audio = list(c.decode(audio=0))
                decoded = np.concatenate([f.to_ndarray().ravel() for f in audio])
                # AAC includes encoder priming. Measure the audible signal on
                # the media timeline rather than the first packet's timestamp.
                audible = np.flatnonzero(np.abs(decoded) > 0.1)
                self.assertAlmostEqual(
                    audio[0].time + audible[0] / sr, start, delta=0.002
                )
                self.assertAlmostEqual(
                    audio[0].time + audible[-1] / sr, start + 1, delta=0.002
                )


if __name__ == "__main__":
    unittest.main()
