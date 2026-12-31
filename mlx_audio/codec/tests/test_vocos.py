import unittest

import mlx.core as mx
import numpy as np

from ..models.vocos import Vocos
from ..models.vocos.mel import log_mel_spectrogram
from ..models.vocos.vocos import ISTFTHead

config_mel = {
    "feature_extractor": {
        "class_path": "vocos.feature_extractors.MelSpectrogramFeatures",
        "init_args": {
            "sample_rate": 24000,
            "n_fft": 1024,
            "hop_length": 256,
            "n_mels": 100,
        },
    },
    "backbone": {
        "class_path": "vocos.models.VocosBackbone",
        "init_args": {
            "input_channels": 100,
            "dim": 512,
            "intermediate_dim": 1536,
            "num_layers": 8,
        },
    },
    "head": {
        "class_path": "vocos.heads.ISTFTHead",
        "init_args": {"dim": 512, "n_fft": 1024, "hop_length": 256},
    },
}

config_encodec = {
    "feature_extractor": {
        "class_path": "vocos.feature_extractors.EncodecFeatures",
        "init_args": {
            "encodec_model": "encodec_24khz",
            "bandwidths": [1.5, 3.0, 6.0, 12.0, 24.0],
        },
    },
    "backbone": {
        "class_path": "vocos.models.VocosBackbone",
        "init_args": {
            "input_channels": 128,
            "dim": 384,
            "intermediate_dim": 1152,
            "num_layers": 8,
            "adanorm_num_embeddings": 4,
        },
    },
    "head": {
        "class_path": "vocos.heads.ISTFTHead",
        "init_args": {"dim": 384, "n_fft": 1280, "hop_length": 320, "padding": "same"},
    },
}


class TestISTFTHead(unittest.TestCase):
    def test_matches_reference_istft(self):
        n_fft, hop, frames = 16, 4, 8
        mx.random.seed(0)
        x = mx.random.normal((1, frames, 8))
        window = np.hanning(n_fft + 1)[:-1]
        for padding, pad in (("center", n_fft // 2), ("same", (n_fft - hop) // 2)):
            with self.subTest(padding=padding):
                head = ISTFTHead(dim=8, n_fft=n_fft, hop_length=hop, padding=padding)
                out = np.array(head.out(x)[0], dtype=np.float64)
                log_mag, phase = np.split(out, 2, axis=-1)
                spectrum = np.minimum(np.exp(log_mag), 1e2) * np.exp(1j * phase)
                signal = np.zeros((frames - 1) * hop + n_fft)
                envelope = np.zeros_like(signal)
                for i, frame in enumerate(np.fft.irfft(spectrum)):
                    span = slice(i * hop, i * hop + n_fft)
                    signal[span] += frame * window
                    envelope[span] += window**2
                expected = signal[pad:-pad] / envelope[pad:-pad]
                np.testing.assert_allclose(
                    np.array(head(x)), expected, rtol=0, atol=1e-4
                )

    def test_same_padding_zero_pad(self):
        head = ISTFTHead(dim=8, n_fft=16, hop_length=16, padding="same")
        x = mx.zeros((1, 4, 8))
        out = head(x)
        self.assertEqual(out.shape, (64,))

    def test_invalid_padding(self):
        with self.assertRaises(ValueError):
            ISTFTHead(dim=8, n_fft=16, hop_length=4, padding="invalid")


class TestVocos(unittest.TestCase):
    """Test Vocos model encoding and decoding."""

    def test_vocos_24khz(self):
        audio = mx.zeros((120_000))

        model = Vocos.from_hparams(config_mel)

        # reconstruct from mel spec
        reconstructed_audio = model(audio)
        self.assertEqual(reconstructed_audio.shape, (119552,))

        # decode from mel spec
        mel_spec = log_mel_spectrogram(audio)
        decoded = model.decode(mel_spec)
        self.assertEqual(decoded.shape, (119552,))

        model = Vocos.from_hparams(config_encodec)

        # reconstruct from encodec codes
        bandwidth_id = [3, 3, 3, 3]  # 24kbps
        reconstructed_audio = model(
            audio, bandwidth_id=mx.array(bandwidth_id)[None, ...]
        )
        self.assertEqual(reconstructed_audio.shape, audio.shape)

        # decode with encodec codes
        codes = model.get_encodec_codes(audio, bandwidth_id=bandwidth_id)
        decoded = model.decode_from_codes(
            codes, bandwidth_id=mx.array(bandwidth_id)[None, ...]
        )
        self.assertEqual(decoded.shape, audio.shape)


if __name__ == "__main__":
    unittest.main()
