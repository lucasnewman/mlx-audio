"""Unit tests for Voxtral Realtime streaming ingestion primitives.

Covers the pieces that do not require downloaded model weights:
- StreamingAudioSource: thread-safe blocking queue of audio samples.
- StreamingMel: parity with compute_mel_spectrogram under many
  chunking regimes.
- StreamingCausalConv1d: parity with CausalConv1d on a randomly
  initialized module (no quantized checkpoint needed).
- AudioEncoder.downsample_and_project: short tail rows stack with
  downsampled chunks (decoder-width empty slice for concat).

The end-to-end (encoder + session) parity lives in a weight-gated
test class that skips cleanly when the model checkpoint is absent.
"""

import os
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio.audio_io import write as audio_write
from mlx_audio.stt.models.voxtral_realtime.audio import (
    compute_mel_filters,
    compute_mel_spectrogram,
)
from mlx_audio.stt.models.voxtral_realtime.config import (
    DecoderConfig,
    EncoderConfig,
    ModelConfig,
)
from mlx_audio.stt.models.voxtral_realtime.encoder import AudioEncoder, CausalConv1d
from mlx_audio.stt.models.voxtral_realtime.streaming import (
    StreamingAudioSource,
    StreamingCausalConv1d,
    StreamingMel,
    VoxtralStreamingSession,
)
from mlx_audio.stt.models.voxtral_realtime.voxtral_realtime import Model
from mlx_audio.stt.tests.test_streaming_session import voxtral_model


def _make_audio(n_samples: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples) / 16000.0
    sig = (
        0.3 * np.sin(2 * np.pi * 440.0 * t)
        + 0.2 * np.sin(2 * np.pi * 1100.0 * t)
        + 0.05 * rng.standard_normal(n_samples)
    )
    return sig.astype(np.float32)


class TestAudioFileLoading(unittest.TestCase):
    def test_stereo_file_is_downmixed(self):
        """A stereo file must keep its duration, not interleave its channels."""
        model = voxtral_model()
        mono = _make_audio(16000)
        for rate in (16000, 48000):
            with self.subTest(rate=rate), tempfile.TemporaryDirectory() as tmp:
                audio = np.repeat(mono, rate // 16000)
                mono_path = os.path.join(tmp, "mono.wav")
                stereo_path = os.path.join(tmp, "stereo.wav")
                audio_write(mono_path, audio, rate)
                audio_write(stereo_path, np.stack([audio, audio], axis=1), rate)

                expected = model._load_audio(mono_path)
                loaded = model._load_audio(stereo_path)
                self.assertEqual(loaded.shape, expected.shape)
                np.testing.assert_allclose(loaded, expected, atol=1e-4)
                self.assertEqual(
                    model.generate(stereo_path).generation_tokens,
                    model.generate(mono_path).generation_tokens,
                )


class TestStreamingAudioSource(unittest.TestCase):
    def test_append_then_read_coalesces(self):
        src = StreamingAudioSource()
        src.append(np.ones(100, dtype=np.float32))
        src.append(np.full(50, 2.0, dtype=np.float32))
        samples, closed = src.read(timeout=0.1)
        self.assertFalse(closed)
        self.assertEqual(samples.shape, (150,))
        self.assertTrue(np.allclose(samples[:100], 1.0))
        self.assertTrue(np.allclose(samples[100:], 2.0))

    def test_close_flushes_and_signals(self):
        src = StreamingAudioSource()
        src.append(np.arange(10, dtype=np.float32))
        src.close()
        samples, closed = src.read(timeout=0.1)
        self.assertEqual(samples.shape, (10,))
        self.assertTrue(closed)

    def test_empty_append_is_noop(self):
        src = StreamingAudioSource()
        src.append(np.zeros(0, dtype=np.float32))
        src.close()
        samples, closed = src.read(timeout=0.1)
        self.assertEqual(samples.size, 0)
        self.assertTrue(closed)

    def test_dtype_coerced_to_float32(self):
        src = StreamingAudioSource()
        src.append(np.arange(5, dtype=np.float64))
        src.close()
        samples, _ = src.read(timeout=0.1)
        self.assertEqual(samples.dtype, np.float32)

    def test_read_blocks_until_producer_appends(self):
        src = StreamingAudioSource()
        observed: list[tuple[np.ndarray, bool]] = []

        def consumer():
            observed.append(src.read(timeout=2.0))

        t = threading.Thread(target=consumer)
        t.start()
        # Give the consumer a moment to block on the empty queue.
        time.sleep(0.05)
        src.append(np.ones(8, dtype=np.float32))
        t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        self.assertEqual(len(observed), 1)
        samples, closed = observed[0]
        self.assertEqual(samples.shape, (8,))
        self.assertFalse(closed)


class TestStreamingMelParity(unittest.TestCase):
    """StreamingMel ∘ close == compute_mel_spectrogram for any chunking."""

    @classmethod
    def setUpClass(cls):
        cls.mel_filters = mx.array(compute_mel_filters(), dtype=mx.float32)

    def _batch(self, audio: np.ndarray) -> np.ndarray:
        mel = compute_mel_spectrogram(mx.array(audio), self.mel_filters)
        mx.eval(mel)
        return np.array(mel)

    def _streaming(self, audio: np.ndarray, chunk: int) -> np.ndarray:
        sm = StreamingMel(self.mel_filters)
        pieces: list[np.ndarray] = []
        for start in range(0, len(audio), chunk):
            out = sm.append(audio[start : start + chunk])
            if out is not None:
                pieces.append(np.array(out))
        tail = sm.close()
        if tail is not None:
            pieces.append(np.array(tail))
        if not pieces:
            return np.zeros((128, 0), dtype=np.float32)
        return np.concatenate(pieces, axis=1)

    def test_parity_matrix(self):
        cases = [
            (16000, 160),
            (16000, 800),
            (16000, 3200),
            (16001, 3200),
            (1600, 200),
            (24157, 1000),
        ]
        # Chunked streaming performs separate FFT/matmul batches, which can drift
        # slightly from the full batch path across MLX backends.
        tol = 3e-4
        for n_samples, chunk in cases:
            with self.subTest(n_samples=n_samples, chunk=chunk):
                audio = _make_audio(n_samples)
                batch = self._batch(audio)
                stream = self._streaming(audio, chunk)
                self.assertEqual(batch.shape, stream.shape)
                self.assertLess(float(np.abs(batch - stream).max()), tol)

    def test_close_is_idempotent(self):
        sm = StreamingMel(self.mel_filters)
        sm.append(_make_audio(1000))
        sm.close()
        # Second close must be a no-op and must not raise.
        self.assertIsNone(sm.close())


class TestStreamingCausalConv1dParity(unittest.TestCase):
    """Streaming wrapper matches the batch CausalConv1d it wraps."""

    def _run_case(self, kernel_size: int, stride: int, n_in: int, chunk: int):
        mx.random.seed(0)
        in_channels, out_channels = 8, 12
        conv = CausalConv1d(in_channels, out_channels, kernel_size, stride=stride)
        # Force-initialize params (MLX Modules lazy init on first call).
        _ = conv(mx.zeros((1, kernel_size, in_channels)))

        x_np = (
            np.random.default_rng(1)
            .standard_normal((n_in, in_channels))
            .astype(np.float32)
        )
        x = mx.array(x_np)

        # Batch reference: CausalConv1d expects [batch, seq, channels].
        batch_out = conv(x[None, :, :]).squeeze(0)
        mx.eval(batch_out)
        batch_np = np.array(batch_out)

        # Streaming: feed chunks, concatenate outputs.
        sc = StreamingCausalConv1d(conv)
        pieces: list[mx.array] = []
        for start in range(0, n_in, chunk):
            piece = sc.step(x[start : start + chunk])
            if piece.shape[0] > 0:
                pieces.append(piece)
        stream_out = (
            mx.concatenate(pieces, axis=0) if pieces else mx.zeros((0, out_channels))
        )
        mx.eval(stream_out)
        stream_np = np.array(stream_out)

        self.assertEqual(batch_np.shape, stream_np.shape)
        self.assertLess(float(np.abs(batch_np - stream_np).max()), 1e-5)

    def test_stride_1(self):
        for chunk in (1, 3, 8, 17):
            with self.subTest(chunk=chunk):
                self._run_case(kernel_size=5, stride=1, n_in=40, chunk=chunk)

    def test_stride_2(self):
        for chunk in (1, 2, 4, 8, 16):
            with self.subTest(chunk=chunk):
                self._run_case(kernel_size=6, stride=2, n_in=40, chunk=chunk)

    def test_stride_2_misaligned_boundaries(self):
        """Boundaries that leave more than kernel-stride trailing inputs must
        still emit every batch output frame (leftover > keep regresses)."""
        mx.random.seed(0)
        conv = CausalConv1d(4, 6, kernel_size=3, stride=2)
        _ = conv(mx.zeros((1, 3, 4)))

        x_np = np.random.default_rng(1).standard_normal((40, 4)).astype(np.float32)
        x = mx.array(x_np)
        batch_out = conv(x[None, :, :]).squeeze(0)
        mx.eval(batch_out)

        # A boundary at 7 leaves 2 unconsumed inputs but keep is only 1.
        for boundary in (7, 9, 3, 13):
            with self.subTest(boundary=boundary):
                sc = StreamingCausalConv1d(conv)
                out = mx.concatenate([sc.step(x[:boundary]), sc.step(x[boundary:])])
                mx.eval(out)
                self.assertEqual(tuple(batch_out.shape), tuple(out.shape))
                self.assertLess(
                    float(np.abs(np.array(batch_out) - np.array(out)).max()), 1e-5
                )

    def test_kernel_equals_stride(self):
        # Edge case: no state carried between calls.
        for chunk in (4, 8, 12):
            with self.subTest(chunk=chunk):
                self._run_case(kernel_size=4, stride=4, n_in=40, chunk=chunk)


class TestVoxtralStreamingSessionMelGrouping(unittest.TestCase):
    def _group(self, chunks: list[int]) -> list[np.ndarray]:
        session = VoxtralStreamingSession.__new__(VoxtralStreamingSession)
        session._mel_frame_group = 8
        session._pending_mel = None
        pieces: list[np.ndarray] = []
        session._encode_mel = lambda mel: pieces.append(np.array(mel))

        mel = mx.arange(2 * sum(chunks), dtype=mx.float32).reshape(2, -1)
        offset = 0
        for width in chunks:
            session._ingest_mel(mel[:, offset : offset + width])
            offset += width
        session._flush_mel()
        return pieces

    def test_packet_boundaries_do_not_change_encoder_groups(self):
        expected = self._group([24])
        for chunks in ([3, 5, 7, 9], [1] * 24, [11, 13]):
            with self.subTest(chunks=chunks):
                actual = self._group(list(chunks))
                self.assertEqual([x.shape for x in expected], [x.shape for x in actual])
                for expected_piece, actual_piece in zip(expected, actual):
                    np.testing.assert_array_equal(expected_piece, actual_piece)

    def test_close_flushes_partial_group(self):
        pieces = self._group([3, 6])
        self.assertEqual([piece.shape[1] for piece in pieces], [8, 1])


class TestAudioEncoder(unittest.TestCase):
    """Weight-free checks on Voxtral Realtime AudioEncoder."""

    def test_downsample_and_project_short_tail_concatenates(self):
        """seq_len < downsample_factor yields (0, decoder_dim), not encoder dim."""
        cfg = EncoderConfig(n_layers=1)
        ds = cfg.downsample_factor
        enc = AudioEncoder(cfg)
        a = enc.downsample_and_project(mx.zeros((2 * ds, cfg.dim), dtype=mx.float32))
        b = enc.downsample_and_project(mx.zeros((ds - 2, cfg.dim), dtype=mx.float32))
        decoder_dim = enc.audio_language_projection_2.weight.shape[0]
        self.assertEqual(tuple(a.shape), (2, decoder_dim))
        self.assertEqual(tuple(b.shape), (0, decoder_dim))
        merged = mx.concatenate([a, b], axis=0)
        mx.eval(merged)
        self.assertEqual(tuple(merged.shape), (2, decoder_dim))


class TestChunkedEncodeDownsample(unittest.TestCase):
    """Chunked generate() and stream=True must match full encoder(mel) across seams."""

    def _make_model(self, sliding_window: int) -> Model:
        mx.random.seed(0)
        config = ModelConfig(
            encoder_args=EncoderConfig(
                dim=32,
                n_layers=1,
                n_heads=2,
                n_kv_heads=2,
                head_dim=16,
                hidden_dim=64,
                sliding_window=sliding_window,
            ),
            decoder=DecoderConfig(
                dim=32,
                n_layers=1,
                n_heads=2,
                n_kv_heads=2,
                head_dim=16,
                hidden_dim=64,
                vocab_size=64,
            ),
            n_left_pad_tokens=2,
            transcription_delay_ms=80,
        )
        model = Model(config)
        # Match the tiny test decoder width instead of the 3072 production width.
        model.encoder.audio_language_projection_0 = nn.Linear(128, 32, bias=False)
        model.encoder.audio_language_projection_2 = nn.Linear(32, 32, bias=False)
        model._tokenizer = SimpleNamespace(
            decode=lambda tokens: "".join(f"<{t}>" for t in tokens)
        )
        return model

    def _capture_decoder_audio_embeds(
        self, model: Model, audio: np.ndarray, *, stream: bool
    ) -> np.ndarray:
        # Zero token embeddings so decoder inputs equal the audio adapter embeddings.
        model.decoder.tok_embeddings.weight = mx.zeros_like(
            model.decoder.tok_embeddings.weight
        )
        model._next_token_mx = lambda logits, temperature: mx.array(3)

        recorded: list[mx.array] = []
        orig_forward = model.decoder.forward

        def spy_forward(embeds, start_pos=0, cache=None):
            recorded.append(embeds)
            return orig_forward(embeds, start_pos=start_pos, cache=cache)

        model.decoder.forward = spy_forward
        if stream:
            list(model.generate(audio, stream=True))
        else:
            model.generate(audio)

        combined = mx.concatenate(recorded, axis=0)
        mx.eval(combined)
        return np.array(combined)

    def test_generate_and_stream_match_full_encoder_across_seams(self):
        cases = [
            # Multi-seam non-divisible sliding window (10 % 4 == 2).
            (10, 16000),
            # Production sliding_window=750 (750 % 4 == 2) with conv_out > 750.
            (750, 16000 * 16),
            # Sliding window smaller than downsample_factor (3 < 4).
            (3, 8000),
            # Neighbor case: short audio staying within sliding window.
            (200, 16000),
        ]
        for sliding_window, n_samples in cases:
            audio = _make_audio(n_samples)
            for stream in (False, True):
                # Metal can use different precision for single-row and batched
                # projections. Compare on CPU to keep the strict tolerance.
                with (
                    mx.stream(mx.cpu),
                    self.subTest(
                        sliding_window=sliding_window,
                        n_samples=n_samples,
                        stream=stream,
                    ),
                ):
                    model = self._make_model(sliding_window)
                    mel, _ = model._prepare_mel(audio)
                    expected = model.encoder(mel)
                    mx.eval(expected)
                    expected_np = np.array(expected)

                    actual_np = self._capture_decoder_audio_embeds(
                        model, audio, stream=stream
                    )
                    self.assertEqual(actual_np.shape, expected_np.shape)
                    np.testing.assert_allclose(actual_np, expected_np, atol=1e-4)

    def test_chunked_greedy_decode_matches_full_encoder_tokens(self):
        audio = _make_audio(16000)

        def make_audio_sensitive_model():
            model = self._make_model(sliding_window=10)
            # Amplify adapter embeddings so decoder token choices depend on audio.
            model.encoder.audio_language_projection_2.weight = (
                model.encoder.audio_language_projection_2.weight * 10.0
            )
            return model

        ref_model = make_audio_sensitive_model()
        ref_model._ensure_ada_scales()
        mel, n_delay = ref_model._prepare_mel(audio)
        adapter_out = ref_model.encoder(mel)
        mx.eval(adapter_out)

        prompt_len = 1 + ref_model.config.n_left_pad_tokens + n_delay
        prompt_ids = [ref_model.config.bos_token_id] + [
            ref_model.config.streaming_pad_token_id
        ] * (prompt_len - 1)
        prefix = adapter_out[:prompt_len] + ref_model.decoder.embed_tokens(
            mx.array(prompt_ids)
        )
        h, cache = ref_model.decoder.forward(prefix, start_pos=0)
        logits = ref_model.decoder.logits(h[-1])
        expected_tokens = []
        for pos in range(prompt_len, adapter_out.shape[0]):
            tok = int(mx.argmax(logits).item())
            expected_tokens.append(tok)
            if tok == ref_model.config.eos_token_id:
                break
            embed = adapter_out[pos] + ref_model.decoder.embed_token(tok)
            h, cache = ref_model.decoder.forward(
                embed[None, :], start_pos=pos, cache=cache
            )
            logits = ref_model.decoder.logits(h.squeeze(0))
        else:
            expected_tokens.append(int(mx.argmax(logits).item()))
        if expected_tokens and expected_tokens[-1] == ref_model.config.eos_token_id:
            expected_tokens = expected_tokens[:-1]
        expected_text = ref_model._tokenizer.decode(expected_tokens).strip()

        batch_text = make_audio_sensitive_model().generate(audio).text
        stream_text = "".join(
            make_audio_sensitive_model().generate(audio, stream=True)
        ).strip()
        self.assertEqual(batch_text, expected_text)
        self.assertEqual(stream_text, expected_text)


def _voxtral_weights_path() -> str:
    return os.environ.get(
        "VOXTRAL_REALTIME_MODEL",
        os.path.expanduser("~/.omlx/models/Voxtral-Mini-4B-Realtime-2602-4bit"),
    )


def _voxtral_weights_available() -> bool:
    path = _voxtral_weights_path()
    return os.path.isdir(path) and any(
        f.endswith(".safetensors") for f in os.listdir(path)
    )


@unittest.skipUnless(
    _voxtral_weights_available(),
    "Voxtral Realtime weights not available (set VOXTRAL_REALTIME_MODEL to enable)",
)
class TestVoxtralStreamingEndToEnd(unittest.TestCase):
    """Parity vs batch, using real quantized weights. Skipped in CI."""

    @classmethod
    def setUpClass(cls):
        from mlx_audio.stt.utils import load_model

        cls.model = load_model(_voxtral_weights_path())

    def test_encoder_streaming_parity(self):
        from mlx_audio.stt.models.voxtral_realtime.streaming import (
            StreamingConvStem,
            StreamingDownsampler,
            StreamingEncoder,
        )

        encoder = self.model.encoder
        rng = np.random.default_rng(0)
        # 320 mel frames is divisible by 8 -> conv_stem out divisible by ds=4,
        # which keeps the streaming output aligned with the batch output (no
        # front-trunc mismatch).
        mel = mx.array((rng.standard_normal((128, 320)) * 0.5).astype(np.float32))

        batch_out = encoder(mel)
        mx.eval(batch_out)

        cs = StreamingConvStem(encoder)
        enc = StreamingEncoder(encoder)
        ds = StreamingDownsampler(encoder)
        pieces: list[mx.array] = []
        chunk = 40
        for start in range(0, mel.shape[1], chunk):
            mel_chunk = mel[:, start : start + chunk]
            out = ds.step(enc.step(cs.step(mel_chunk)))
            if out.shape[0] > 0:
                pieces.append(out)
        stream_out = mx.concatenate(pieces, axis=0)
        mx.eval(stream_out)

        self.assertEqual(tuple(batch_out.shape), tuple(stream_out.shape))
        diff = float(mx.max(mx.abs(batch_out - stream_out)).item())
        # Permissive: 4-bit quant + many ops. Scripts observe ~1e-2.
        self.assertLess(diff, 2e-2)

    def test_session_runs_to_completion(self):
        """Drip-feed silence; session must terminate and yield str deltas."""
        audio = np.zeros(16000 * 2, dtype=np.float32)

        sess = self.model.create_streaming_session()
        chunk = 3200  # 200 ms
        for start in range(0, len(audio), chunk):
            sess.feed(audio[start : start + chunk])
        sess.close()

        pieces: list[str] = []
        steps = 0
        while not sess.done:
            pieces.extend(sess.step(max_decode_tokens=8))
            steps += 1
            self.assertLess(steps, 2000, "session.step made no progress")
        self.assertTrue(all(isinstance(p, str) for p in pieces))


if __name__ == "__main__":
    unittest.main()
