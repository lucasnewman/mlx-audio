import unittest

import mlx.core as mx

from ..models.snac import SNAC
from ..models.snac.layers import NoiseBlock, WNConvTranspose1d

config = {
    "sampling_rate": 24000,
    "encoder_dim": 48,
    "encoder_rates": [2, 4, 8, 8],
    "decoder_dim": 1024,
    "decoder_rates": [8, 8, 4, 2],
    "attn_window_size": None,
    "codebook_size": 4096,
    "codebook_dim": 8,
    "vq_strides": [4, 2, 1],
    "noise": True,
    "depthwise": True,
}


class TestSNAC(unittest.TestCase):
    """Test SNAC model encoding and decoding."""

    def test_snac(self):
        audio = mx.zeros((1, 1, 120_000))

        model = SNAC(**config)
        codes = model.encode(audio)
        self.assertEqual(len(codes), 3)
        self.assertEqual(codes[0].shape, (1, 59))
        self.assertEqual(codes[1].shape, (1, 118))
        self.assertEqual(codes[2].shape, (1, 236))

        reconstructed = model.decode(codes).squeeze(-1)
        self.assertEqual(reconstructed.shape, (1, 120_832))

    def test_forward_matches_trimmed_decode(self):
        model = SNAC(
            encoder_dim=4,
            encoder_rates=[2, 3],
            decoder_dim=16,
            decoder_rates=[3, 2],
            attn_window_size=None,
            codebook_size=16,
            vq_strides=[2, 1],
            noise=False,
        )
        audio = mx.random.normal((2, 1, 35))
        reconstructed, _ = model(audio)
        decoded = model.decode(model.encode(audio))

        self.assertEqual(reconstructed.shape, (2, 35, 1))
        self.assertTrue(mx.allclose(reconstructed, decoded[:, :35, :], atol=1e-6))

    def test_conv_transpose_output_length(self):
        x = mx.ones((1, 5, 4))
        for stride in (2, 4):
            with self.subTest(stride=stride):
                conv = WNConvTranspose1d(
                    4, 2, kernel_size=2 * stride, stride=stride, padding=stride // 2
                )
                self.assertEqual(conv(x).shape, (1, 5 * stride, 2))

    def test_noise_varies_over_time(self):
        y = NoiseBlock(4)(mx.ones((1, 11, 4)))
        self.assertGreater(mx.max(mx.abs(y[:, 1:] - y[:, :-1])).item(), 0)


if __name__ == "__main__":
    unittest.main()
