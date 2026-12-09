import unittest
from unittest import mock

import mlx.core as mx
import numpy as np

from ..models.encodec import Encodec, EncodecConfig
from ..models.encodec.encodec import LSTM, lstm_custom, lstm_fallback

config = EncodecConfig(
    audio_channels=1,
    chunk_length_s=None,
    codebook_dim=128,
    codebook_size=1024,
    compress=2,
    dilation_growth_rate=2,
    hidden_size=128,
    kernel_size=7,
    last_kernel_size=7,
    model_type="encodec",
    norm_type="weight_norm",
    normalize=False,
    num_filters=32,
    num_lstm_layers=2,
    num_residual_layers=1,
    overlap=None,
    pad_mode="reflect",
    residual_kernel_size=3,
    sampling_rate=24000,
    target_bandwidths=[1.5, 3.0, 6.0, 12.0, 24.0],
    trim_right_ratio=1.0,
    upsampling_ratios=[8, 5, 4, 2],
    use_causal_conv=True,
)


def _lstm_step_numpy(x, h_in, cell, time_step):
    i, f, g, o = np.split(x[:, time_step, :] + h_in, 4, axis=-1)
    i = 1 / (1 + np.exp(-i))
    f = 1 / (1 + np.exp(-f))
    o = 1 / (1 + np.exp(-o))
    cell = f * cell + i * np.tanh(g)
    return o * np.tanh(cell), cell


class TestLSTMFallback(unittest.TestCase):
    def test_no_metal_sequence_matches_numpy(self):
        rng = np.random.default_rng(43)
        for batch, steps, inputs, hidden_size in ((1, 1, 3, 1), (2, 4, 5, 17)):
            with self.subTest(shape=(batch, steps, inputs, hidden_size)):
                x = rng.standard_normal((batch, steps, inputs)).astype(np.float32)
                wx = rng.normal(0, 0.2, (4 * hidden_size, inputs)).astype(np.float32)
                wh = rng.normal(0, 0.2, (4 * hidden_size, hidden_size)).astype(
                    np.float32
                )
                b = rng.normal(0, 0.2, (4 * hidden_size,)).astype(np.float32)
                projected = x @ wx.T + b
                hidden = np.zeros((batch, hidden_size), dtype=np.float32)
                cell = np.zeros_like(hidden)
                expected = []
                for t in range(steps):
                    hidden, cell = _lstm_step_numpy(projected, hidden @ wh.T, cell, t)
                    expected.append(hidden)
                devices = [mx.cpu, mx.gpu] if mx.metal.is_available() else [mx.cpu]
                for device in devices:
                    with self.subTest(device=device), mx.stream(device):
                        layer = LSTM(inputs, hidden_size, bias=True)
                        layer.Wx = mx.array(wx)
                        layer.Wh = mx.array(wh)
                        layer.bias = mx.array(b)
                        with (
                            mock.patch.object(
                                mx.metal, "is_available", return_value=False
                            ),
                            mock.patch(
                                "mlx_audio.codec.models.encodec.encodec._lstm_kernel",
                                side_effect=AssertionError(
                                    "Metal kernel called without Metal"
                                ),
                            ),
                        ):
                            actual = layer(mx.array(x))
                            mx.eval(actual)
                        # GPU float32 matmuls may use TF32 products.
                        atol, rtol = (5e-4, 2e-3) if device == mx.gpu else (1e-5, 0)
                        np.testing.assert_allclose(
                            np.array(actual),
                            np.stack(expected, axis=1),
                            atol=atol,
                            rtol=rtol,
                        )

    @unittest.skipUnless(mx.metal.is_available(), "Metal is not available")
    def test_metal_matches_fallback(self):
        rng = np.random.default_rng(44)
        cases = (
            (1, 4, 7),
            (2, 4, 33),
            (3, 5, 1),
            (2, 3, 257),
            (2, 2, 512),
        )
        for dtype, atol, rtol in (
            (mx.float32, 1e-5, 0.0),
            (mx.float16, 2e-3, 2e-3),
            (mx.bfloat16, 2e-2, 2e-2),
        ):
            for batch, steps, hidden_size in cases:
                with self.subTest(dtype=dtype, shape=(batch, steps, hidden_size)):
                    x = mx.array(
                        rng.standard_normal((batch, steps, 4 * hidden_size)), dtype
                    )
                    h_in = mx.array(
                        rng.standard_normal((batch, 4 * hidden_size)), dtype
                    )
                    cell = mx.array(rng.standard_normal((batch, hidden_size)), dtype)
                    for t in (0, steps - 1, -1):
                        actual = lstm_custom(x, h_in, cell, t)
                        expected = lstm_fallback(x, h_in, cell, t)
                        for out, ref in zip(actual, expected):
                            self.assertEqual(out.dtype, ref.dtype)
                            self.assertEqual(out.shape, ref.shape)
                            np.testing.assert_allclose(
                                np.array(out.astype(mx.float32)),
                                np.array(ref.astype(mx.float32)),
                                atol=atol,
                                rtol=rtol,
                            )

    @unittest.skipUnless(mx.metal.is_available(), "Metal is not available")
    def test_metal_edge_cases(self):
        rng = np.random.default_rng(46)

        # Non-contiguous sliced and transposed inputs
        x_base = mx.array(rng.standard_normal((4, 6, 4 * 32)).astype(np.float32))
        x_nc = x_base[::2, 1::2, :]
        h_nc = x_base[::2, 0, :]
        c_nc = mx.array(rng.standard_normal((32, 4)).astype(np.float32)).T[::2, :]
        for out, ref in zip(
            lstm_custom(x_nc, h_nc, c_nc, 2), lstm_fallback(x_nc, h_nc, c_nc, 2)
        ):
            np.testing.assert_allclose(np.array(out), np.array(ref), atol=1e-5, rtol=0)

        # Mixed input dtypes promote consistently with lstm_fallback
        x_f16 = mx.array(rng.standard_normal((2, 3, 16)), mx.float16)
        h_f32 = mx.array(rng.standard_normal((2, 16)), mx.float32)
        c_f32 = mx.array(rng.standard_normal((2, 4)), mx.float32)
        for out, ref in zip(
            lstm_custom(x_f16, h_f32, c_f32, 1), lstm_fallback(x_f16, h_f32, c_f32, 1)
        ):
            self.assertEqual(out.dtype, mx.float32)
            np.testing.assert_allclose(np.array(out), np.array(ref), atol=1e-5, rtol=0)

        # Extreme and large-negative values match lstm_fallback without cancellation
        vals = np.array(
            [100.0, -100.0, -17.0, -20.0, np.inf, -np.inf, np.nan, 0.0],
            dtype=np.float32,
        )
        x_ext = mx.array(np.tile(vals, (2, 1, 4)))
        h_ext = mx.zeros((2, 32), mx.float32)
        c_ext = mx.full((2, 8), 2.0, mx.float32)
        actual_ext = lstm_custom(x_ext, h_ext, c_ext, 0)
        self.assertIsInstance(actual_ext, tuple)
        self.assertTrue(bool(np.all(np.array(actual_ext[0])[:, 2:4] > 0)))
        self.assertTrue(bool(np.all(np.array(actual_ext[1])[:, 2:4] > 0)))
        for out, ref in zip(actual_ext, lstm_fallback(x_ext, h_ext, c_ext, 0)):
            np.testing.assert_allclose(
                np.array(out), np.array(ref), atol=0, rtol=1e-5, equal_nan=True
            )

        # Zero-sized batch or hidden dimension
        for batch, hidden_size in ((0, 4), (2, 0)):
            x0 = mx.zeros((batch, 3, 4 * hidden_size), mx.float32)
            h0 = mx.zeros((batch, 4 * hidden_size), mx.float32)
            c0 = mx.zeros((batch, hidden_size), mx.float32)
            res0 = lstm_custom(x0, h0, c0, 0)
            self.assertIsInstance(res0, tuple)
            h_out, c_out = res0
            self.assertEqual(h_out.shape, (batch, hidden_size))
            self.assertEqual(c_out.shape, (batch, hidden_size))

        # Shape, dtype, and time_step validation
        x_valid = mx.zeros((2, 3, 16), mx.float32)
        h_valid = mx.zeros((2, 16), mx.float32)
        c_valid = mx.zeros((2, 4), mx.float32)
        with self.assertRaises(ValueError):
            lstm_custom(mx.zeros((2, 16), mx.float32), h_valid, c_valid, 0)
        with self.assertRaises(ValueError):
            lstm_custom(x_valid, mx.zeros((1, 16), mx.float32), c_valid, 0)
        with self.assertRaises(ValueError):
            lstm_custom(x_valid, h_valid, mx.zeros((2, 5), mx.float32), 0)
        with self.assertRaises(ValueError):
            lstm_custom(
                x_valid.astype(mx.complex64),
                h_valid.astype(mx.complex64),
                c_valid.astype(mx.complex64),
                0,
            )
        with self.assertRaises(TypeError):
            lstm_custom(x_valid, h_valid, c_valid, True)
        with self.assertRaises(IndexError):
            lstm_custom(x_valid, h_valid, c_valid, 3)
        with self.assertRaises(IndexError):
            lstm_custom(x_valid, h_valid, c_valid, -4)

    def test_lstm_explicit_state_empty_sequence_and_cpu_stream(self):
        rng = np.random.default_rng(47)
        batch, steps, inputs, hidden_size = 3, 5, 6, 33
        x_np = rng.standard_normal((batch, steps, inputs)).astype(np.float32)
        wx = rng.normal(0, 0.2, (4 * hidden_size, inputs)).astype(np.float32)
        wh = rng.normal(0, 0.2, (4 * hidden_size, hidden_size)).astype(np.float32)
        b = rng.normal(0, 0.2, (4 * hidden_size,)).astype(np.float32)
        h0 = rng.normal(0, 0.5, (batch, hidden_size)).astype(np.float32)
        c0 = rng.normal(0, 0.5, (batch, hidden_size)).astype(np.float32)

        projected = x_np @ wx.T + b
        hidden = h0.copy()
        cell = c0.copy()
        expected = []
        for t in range(steps):
            hidden, cell = _lstm_step_numpy(projected, hidden @ wh.T, cell, t)
            expected.append(hidden)
        expected_arr = np.stack(expected, axis=1)

        layer = LSTM(inputs, hidden_size, bias=True)
        layer.Wx = mx.array(wx)
        layer.Wh = mx.array(wh)
        layer.bias = mx.array(b)

        # CPU stream must use fallback even when Metal is available
        with (
            mx.stream(mx.cpu),
            mock.patch(
                "mlx_audio.codec.models.encodec.encodec._lstm_kernel",
                side_effect=AssertionError("Metal kernel called on CPU stream"),
            ),
        ):
            cpu_out = layer(mx.array(x_np), hidden=mx.array(h0), cell=mx.array(c0))
            mx.eval(cpu_out)
        np.testing.assert_allclose(np.array(cpu_out), expected_arr, atol=1e-5, rtol=0)

        # Empty time dimension returns (B, 0, hidden_size); 2D/complex inputs raise
        empty_out = layer(mx.zeros((batch, 0, inputs), mx.float32))
        self.assertEqual(empty_out.shape, (batch, 0, hidden_size))
        with self.assertRaises(ValueError):
            layer(mx.zeros((0, inputs), mx.float32))
        with self.assertRaises(ValueError):
            layer(mx.zeros((batch, 0, inputs), mx.complex64))

        if mx.metal.is_available():
            with mx.stream(mx.gpu):
                gpu_out = layer(mx.array(x_np), hidden=mx.array(h0), cell=mx.array(c0))
                mx.eval(gpu_out)
            np.testing.assert_allclose(
                np.array(gpu_out), expected_arr, atol=5e-4, rtol=2e-3
            )


class TestEncodec(unittest.TestCase):
    """Test EnCodec model encoding and decoding."""

    def assert_model_outputs_close(self, actual, expected):
        # Convolutions and matmuls accumulate rounding error differently across
        # devices and batch sizes. Compare the relative L2 error of the output.
        expected = np.asarray(expected)
        self.assertEqual(actual.shape, expected.shape)
        self.assertLessEqual(
            np.linalg.norm(actual - expected), 2e-3 * np.linalg.norm(expected)
        )

    def test_no_metal_random_weights_smoke(self):
        rng = np.random.default_rng(45)
        model = Encodec(
            EncodecConfig(
                num_filters=2,
                hidden_size=4,
                codebook_dim=4,
                codebook_size=16,
                num_lstm_layers=1,
                upsampling_ratios=[2, 2],
                target_bandwidths=[20.0],
                sampling_rate=8000,
            )
        )
        model.apply(lambda p: mx.array(rng.normal(0, 0.1, p.shape).astype(np.float32)))
        audio = mx.array(rng.standard_normal((1, 64, 1)).astype(np.float32))
        with (
            mock.patch.object(mx.metal, "is_available", return_value=False),
            mock.patch(
                "mlx_audio.codec.models.encodec.encodec._lstm_kernel",
                side_effect=AssertionError("Metal kernel called without Metal"),
            ),
        ):
            codes, scales = model.encode(audio)
            audio_out = model.decode(codes, scales)
            mx.eval(codes, audio_out)
        self.assertEqual(codes.shape, (1, 1, 1, 16))
        self.assertEqual(audio_out.shape, audio.shape)
        self.assertTrue(bool(mx.all(mx.isfinite(audio_out))))

    def test_encodec_24khz(self):
        model = Encodec(config)

        audio = mx.zeros((1, 120_000, 1))

        # default bandwidth
        codes, scales = model.encode(audio)
        self.assertEqual(codes.shape, (1, 1, 2, 375))

        audio_out = model.decode(codes, scales)
        self.assertEqual(audio_out.shape, (1, 120_000, 1))

        # 6kbps bandwidth
        codes, scales = model.encode(audio, bandwidth=6)
        self.assertEqual(codes.shape, (1, 1, 8, 375))

        audio_out = model.decode(codes, scales)
        self.assertEqual(audio_out.shape, (1, 120_000, 1))

    def test_batched_encode_decode_matches_single_item(self):
        rng = np.random.default_rng(48)
        for normalize in (False, True):
            with self.subTest(normalize=normalize):
                model = Encodec(
                    EncodecConfig(
                        num_filters=4,
                        hidden_size=8,
                        codebook_dim=8,
                        codebook_size=16,
                        num_lstm_layers=2,
                        upsampling_ratios=[2, 2],
                        target_bandwidths=[20.0],
                        sampling_rate=8000,
                        normalize=normalize,
                    )
                )
                model.apply(
                    lambda p: mx.array(
                        rng.normal(
                            0, 1.0 / np.sqrt(max(p.shape[-1], 1)), p.shape
                        ).astype(np.float32)
                    )
                )
                audio = mx.array(rng.standard_normal((3, 64, 1)).astype(np.float32))

                # Verify continuous encoder outputs are distinct across batch items
                # and match per-item execution (avoids VQ argmax boundary sensitivity).
                enc_batched = model.encoder(audio)
                mx.eval(enc_batched)
                enc_np = np.array(enc_batched)
                self.assertGreater(
                    float(np.max(np.abs(enc_np[0] - enc_np[1]))),
                    0.1,
                )
                self.assertGreater(
                    float(np.max(np.abs(enc_np[1] - enc_np[2]))),
                    0.1,
                )
                for b in range(audio.shape[0]):
                    enc_single = model.encoder(audio[b : b + 1])
                    mx.eval(enc_single)
                    self.assert_model_outputs_close(enc_np[b : b + 1], enc_single)

                # Verify end-to-end batched encode/decode shapes and finiteness.
                codes, scales = model.encode(audio)
                audio_out = model.decode(codes, scales)
                mx.eval(codes, audio_out)
                self.assertEqual(codes.shape, (1, 3, 1, 16))
                self.assertEqual(audio_out.shape, audio.shape)
                self.assertTrue(bool(mx.all(mx.isfinite(audio_out))))

                # Verify batched decode directly with distinct non-constant codes so
                # audio_codes[0] and decoder batched LSTM are strongly exercised.
                distinct_codes = mx.array(
                    rng.integers(0, 16, size=(1, 3, 1, 16), dtype=np.int32)
                )
                decoded_batched = model.decode(distinct_codes, scales)
                mx.eval(decoded_batched)
                dec_np = np.array(decoded_batched)
                decoded_batch_first = model.decode(
                    distinct_codes.swapaxes(0, 1), scales
                )
                np.testing.assert_array_equal(np.array(decoded_batch_first), dec_np)
                self.assertGreater(
                    float(np.max(np.abs(dec_np[0] - dec_np[1]))),
                    0.1,
                )
                self.assertGreater(
                    float(np.max(np.abs(dec_np[1] - dec_np[2]))),
                    0.1,
                )
                for b in range(audio.shape[0]):
                    item_scale = [None if scales[0] is None else scales[0][b : b + 1]]
                    decoded_single = model.decode(
                        distinct_codes[:, b : b + 1], item_scale
                    )
                    mx.eval(decoded_single)
                    self.assert_model_outputs_close(dec_np[b : b + 1], decoded_single)

                # Verify Metal batched encoder and decoder match the CPU fallback.
                with mx.stream(mx.cpu):
                    enc_cpu = model.encoder(audio)
                    dec_cpu = model.decode(distinct_codes, scales)
                    mx.eval(enc_cpu, dec_cpu)
                self.assert_model_outputs_close(enc_np, enc_cpu)
                self.assert_model_outputs_close(dec_np, dec_cpu)

                # Multiple chunks when chunk_length_s is None must raise even for B=1
                two_frames = mx.concatenate([codes[:, :1], codes[:, :1]], axis=0)
                with self.assertRaises(ValueError):
                    model.decode(two_frames, [scales[0], scales[0]])


if __name__ == "__main__":
    unittest.main()
