import unittest

import mlx.core as mx

from ..models.s3 import S3TokenizerV2
from ..models.s3.model_v2 import ModelConfig
from ..models.s3.utils import log_mel_spectrogram


class TestS3TokenizerV2(unittest.TestCase):
    """Test S3TokenizerV2 model encoding and decoding."""

    def test_s3_tokenizer_v2(self):
        audio = mx.zeros((160_000))
        mel = log_mel_spectrogram(audio)

        model = S3TokenizerV2("speech_tokenizer_v2_25hz")

        mel_batch = mel[None, ...]  # (1, n_mels, T)
        mel_len = mx.array([mel.shape[1]], dtype=mx.int32)

        codes, code_lens = model(mel_batch, mel_len)
        self.assertEqual(codes.shape, (1, 251))

        codes = codes[0, : code_lens[0].item()]
        self.assertEqual(codes.shape, (251,))


class TestS3TokenizerV2Batching(unittest.TestCase):
    def _model(self, n_head):
        mx.random.seed(0)
        config = ModelConfig(
            n_audio_state=64 * n_head, n_audio_head=n_head, n_audio_layer=1
        )
        model = S3TokenizerV2("speech_tokenizer_v2_25hz", config)
        mx.eval(model.parameters())
        return model

    def _mel(self, n_frames):
        return mx.random.normal((128, n_frames))

    def test_batch_size_differs_from_heads(self):
        model = self._model(n_head=4)
        mel = mx.stack([self._mel(200), self._mel(200)])
        codes, code_lens = model(mel, mx.array([200, 120], dtype=mx.int32))
        self.assertEqual(codes.shape, (2, 50))
        self.assertEqual(code_lens.tolist(), [50, 30])

    def test_batch_matches_single_items(self):
        model = self._model(n_head=2)
        lens = [200, 120]
        mels = [self._mel(n) for n in lens]
        batch = mx.stack([mels[0], mx.pad(mels[1], [(0, 0), (0, lens[0] - lens[1])])])
        hidden, hidden_lens = model.encoder(batch, mx.array(lens, dtype=mx.int32))
        for i, (m, n) in enumerate(zip(mels, lens)):
            single, single_len = model.encoder(m[None], mx.array([n], dtype=mx.int32))
            k = single_len.item()
            self.assertEqual(hidden_lens[i].item(), k)
            self.assertTrue(mx.allclose(hidden[i, :k], single[0], atol=1e-4).item())

    def test_single_long_clip(self):
        model = self._model(n_head=4)
        codes, code_lens = model(self._mel(3100)[None], mx.array([3100]))
        self.assertEqual(code_lens.tolist(), [775])
        self.assertEqual(codes.shape, (1, 775))

    def test_long_clip_token_count(self):
        model = self._model(n_head=4)
        for n in [3001, 5201, 5399, 5600, 8000]:
            mel = self._mel(n)[None]
            mel_len = mx.array([n], dtype=mx.int32)
            _, expected = model.quantize_simple(mel, mel_len)
            codes, code_lens = model(mel, mel_len)
            self.assertEqual(code_lens.tolist(), expected.tolist(), n)
            self.assertEqual(codes.shape, (1, expected.item()))
