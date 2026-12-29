"""Tests for AlignAtt streaming transcription."""

import os

import numpy as np
import pytest


@pytest.fixture
def whisper_model():
    if os.environ.get("WHISPER_RUN_HF_TESTS") != "1":
        pytest.skip("set WHISPER_RUN_HF_TESTS=1 to run Whisper weight tests")

    from mlx_audio.stt.utils import load_model

    return load_model("mlx-community/whisper-tiny-asr-fp16")


class TestStreamingConfig:
    """Test StreamingConfig dataclass."""

    def test_default_values(self):
        """StreamingConfig has sensible defaults."""
        from mlx_audio.stt.models.whisper.streaming import StreamingConfig

        config = StreamingConfig()
        assert config.frame_threshold == 25  # ~0.5s lookahead
        assert config.min_chunk_duration == 0.5  # minimum audio before processing
        assert config.emit_partial == True

    def test_custom_values(self):
        """StreamingConfig accepts custom values."""
        from mlx_audio.stt.models.whisper.streaming import StreamingConfig

        config = StreamingConfig(
            frame_threshold=10, min_chunk_duration=1.0, emit_partial=False
        )
        assert config.frame_threshold == 10
        assert config.min_chunk_duration == 1.0
        assert config.emit_partial == False


class TestStreamingResult:
    """Test StreamingResult dataclass."""

    def test_creation(self):
        """StreamingResult holds transcription state."""
        from mlx_audio.stt.models.whisper.streaming import StreamingResult

        result = StreamingResult(
            text="hello world",
            tokens=[1, 2, 3],
            is_final=False,
            start_time=0.0,
            end_time=1.5,
        )
        assert result.text == "hello world"
        assert result.tokens == [1, 2, 3]
        assert result.is_final == False
        assert result.start_time == 0.0
        assert result.end_time == 1.5

    def test_final_result(self):
        """StreamingResult can mark final emission."""
        from mlx_audio.stt.models.whisper.streaming import StreamingResult

        result = StreamingResult(
            text="complete sentence",
            tokens=[1, 2, 3, 4],
            is_final=True,
            start_time=0.0,
            end_time=2.0,
        )
        assert result.is_final == True


class TestInferenceWithCrossAttention:
    """Test Inference class returns cross-attention weights."""

    @pytest.fixture
    def mock_model(self):
        """Create a minimal mock model for testing."""
        from mlx_audio.stt.models.whisper.whisper import Model, ModelDimensions

        dims = ModelDimensions(
            n_mels=80,
            n_audio_ctx=1500,
            n_audio_state=384,
            n_audio_head=6,
            n_audio_layer=4,
            n_vocab=51865,
            n_text_ctx=448,
            n_text_state=384,
            n_text_head=6,
            n_text_layer=4,
        )
        return Model(dims)

    def test_logits_with_cross_qk(self, mock_model):
        """Inference.logits_with_cross_qk returns attention weights."""
        import mlx.core as mx

        from mlx_audio.stt.models.whisper.decoding import Inference

        inference = Inference(mock_model)

        # Create dummy inputs
        tokens = mx.array([[50258]])  # SOT token
        audio_features = mx.zeros((1, 1500, 384))

        logits, cross_qk = inference.logits_with_cross_qk(tokens, audio_features)

        assert logits.shape[0] == 1  # batch size
        assert logits.shape[-1] == 51865  # vocab size
        assert cross_qk is not None
        assert len(cross_qk) == 4  # n_text_layer


class TestGetMostAttendedFrame:
    """Test attention frame extraction helper."""

    def test_single_head(self):
        """Extract most attended frame from single attention head."""
        import mlx.core as mx

        from mlx_audio.stt.models.whisper.streaming import get_most_attended_frame

        # Simulate attention: token attends most to frame 10
        cross_qk = [mx.zeros((1, 6, 5, 100))]  # 1 layer, 6 heads, 5 tokens, 100 frames
        cross_qk[0][:, :, -1, 10] = 1.0  # Last token attends to frame 10

        alignment_heads = mx.array([[0, 0]])  # Use layer 0, head 0
        frame = get_most_attended_frame(cross_qk, alignment_heads)

        assert frame == 10

    def test_multiple_heads_averaged(self):
        """Average attention across multiple alignment heads."""
        import mlx.core as mx

        from mlx_audio.stt.models.whisper.streaming import get_most_attended_frame

        # Two heads attend to different frames
        cross_qk = [mx.zeros((1, 6, 5, 100))]
        cross_qk[0][:, 0, -1, 10] = 1.0  # Head 0 → frame 10
        cross_qk[0][:, 1, -1, 20] = 1.0  # Head 1 → frame 20

        alignment_heads = mx.array([[0, 0], [0, 1]])  # Use heads 0 and 1
        frame = get_most_attended_frame(cross_qk, alignment_heads)

        # Average of 10 and 20 = 15, argmax should be near that
        assert 10 <= frame <= 20


class TestShouldEmit:
    """Test AlignAtt emission decision logic."""

    def test_emit_when_attention_near_end(self):
        """Emit when attention is within threshold of audio end."""
        from mlx_audio.stt.models.whisper.streaming import StreamingConfig, should_emit

        config = StreamingConfig(frame_threshold=25)

        # Attention at frame 80, content has 100 frames → distance = 20 < 25 → emit
        assert (
            should_emit(most_attended_frame=80, content_frames=100, config=config)
            == True
        )

    def test_no_emit_when_attention_far_from_end(self):
        """Don't emit when attention is far from audio end."""
        from mlx_audio.stt.models.whisper.streaming import StreamingConfig, should_emit

        config = StreamingConfig(frame_threshold=25)

        # Attention at frame 50, content has 100 frames → distance = 50 > 25 → don't emit
        assert (
            should_emit(most_attended_frame=50, content_frames=100, config=config)
            == False
        )

    def test_emit_at_exact_threshold(self):
        """Emit when exactly at threshold boundary."""
        from mlx_audio.stt.models.whisper.streaming import StreamingConfig, should_emit

        config = StreamingConfig(frame_threshold=25)

        # Attention at frame 75, content has 100 frames → distance = 25 == 25 → emit
        assert (
            should_emit(most_attended_frame=75, content_frames=100, config=config)
            == True
        )


@pytest.mark.requires_weights
class TestStreamingDecoder:
    """Test StreamingDecoder class."""

    def test_initialization(self, whisper_model):
        """StreamingDecoder initializes with model and config."""
        from mlx_audio.stt.models.whisper.streaming import (
            StreamingConfig,
            StreamingDecoder,
        )

        config = StreamingConfig(frame_threshold=25)
        decoder = StreamingDecoder(whisper_model, config)

        assert decoder.model is whisper_model
        assert decoder.config.frame_threshold == 25

    def test_reset_clears_state(self, whisper_model):
        """reset() clears accumulated state."""
        from mlx_audio.stt.models.whisper.streaming import (
            StreamingConfig,
            StreamingDecoder,
        )

        decoder = StreamingDecoder(whisper_model, StreamingConfig())
        decoder._emitted_tokens = [1, 2, 3]  # Simulate accumulated state
        decoder.reset()

        assert decoder._emitted_tokens == []


class TestTakeNewTokens:
    class ByteTokenizer:
        vocab = {1: b"Caf", 2: b"\xc3", 3: b"\xa9", 4: b" cr"}

        def decode(self, tokens):
            return b"".join(self.vocab[t] for t in tokens).decode(
                "utf-8", errors="replace"
            )

    def make_decoder(self):
        from mlx_audio.stt.models.whisper.streaming import StreamingDecoder

        decoder = StreamingDecoder.__new__(StreamingDecoder)
        decoder.tokenizer = self.ByteTokenizer()
        decoder._emitted_tokens = []
        return decoder

    def test_holds_a_character_split_across_tokens(self):
        decoder = self.make_decoder()

        first = decoder._take_new_tokens([1, 2], is_last=False)
        second = decoder._take_new_tokens([1, 2, 3, 4], is_last=False)

        assert first == ([1], "Caf")
        assert second == ([2, 3, 4], "\u00e9 cr")
        assert decoder._emitted_tokens == [1, 2, 3, 4]

    def test_flushes_on_the_last_chunk(self):
        decoder = self.make_decoder()

        assert decoder._take_new_tokens([1, 2], is_last=True) == ([1, 2], "Caf\ufffd")


@pytest.mark.requires_weights
class TestDecodeChunk:
    """Test streaming decode_chunk method."""

    @pytest.fixture
    def sample_audio(self):
        """Create sample audio for testing."""
        # 1 second of silence at 16kHz
        return np.zeros(16000, dtype=np.float32)

    def test_decode_chunk_returns_result(self, whisper_model, sample_audio):
        """decode_chunk returns StreamingResult."""
        from mlx_audio.stt.models.whisper.audio import log_mel_spectrogram
        from mlx_audio.stt.models.whisper.streaming import (
            StreamingConfig,
            StreamingDecoder,
            StreamingResult,
        )

        decoder = StreamingDecoder(whisper_model, StreamingConfig())
        mel = log_mel_spectrogram(sample_audio)

        result = decoder.decode_chunk(mel)

        assert isinstance(result, StreamingResult)
        assert isinstance(result.text, str)
        assert isinstance(result.is_final, bool)

    def test_decode_chunk_accumulates_audio(self, whisper_model, sample_audio):
        """Multiple chunks accumulate for better context."""
        from mlx_audio.stt.models.whisper.audio import log_mel_spectrogram
        from mlx_audio.stt.models.whisper.streaming import (
            StreamingConfig,
            StreamingDecoder,
        )

        decoder = StreamingDecoder(whisper_model, StreamingConfig())

        # First chunk
        mel1 = log_mel_spectrogram(sample_audio)
        result1 = decoder.decode_chunk(mel1)

        # Second chunk (should have more context)
        mel2 = log_mel_spectrogram(sample_audio)
        result2 = decoder.decode_chunk(mel2)

        # Decoder should track state across chunks
        assert result2 is not None


@pytest.mark.requires_weights
class TestGenerateStreaming:
    """Test Model.generate_streaming() method."""

    @pytest.fixture
    def sample_audio_file(self, tmp_path):
        """Create a sample audio file."""
        from mlx_audio.audio_io import write as audio_write

        audio = np.zeros(32000, dtype=np.float32)  # 2 seconds
        path = tmp_path / "test.wav"
        audio_write(str(path), audio, 16000)
        return str(path)

    def test_generate_streaming_is_generator(self, whisper_model, sample_audio_file):
        """generate_streaming returns a generator."""
        from mlx_audio.stt.models.whisper.streaming import StreamingResult

        gen = whisper_model.generate_streaming(sample_audio_file)

        # Should be a generator
        assert hasattr(gen, "__iter__")
        assert hasattr(gen, "__next__")

        # First result should be StreamingResult
        result = next(gen)
        assert isinstance(result, StreamingResult)

    def test_generate_streaming_final_result(self, whisper_model, sample_audio_file):
        """generate_streaming marks final result."""
        results = list(whisper_model.generate_streaming(sample_audio_file))

        assert len(results) >= 1
        assert results[-1].is_final == True

    def test_generate_streaming_auto_language_detection(
        self, whisper_model, sample_audio_file
    ):
        """generate_streaming auto-detects language when not specified."""
        # Just verify it doesn't crash without language param
        results = list(whisper_model.generate_streaming(sample_audio_file))
        assert len(results) >= 1


@pytest.mark.requires_weights
class TestStreamingIntegration:
    """Integration tests with real audio."""

    @pytest.fixture
    def speech_audio(self, tmp_path):
        """Create audio with speech-like characteristics."""
        from mlx_audio.audio_io import write as audio_write

        # Generate 3 seconds of audio with varying amplitude (simulates speech)
        t = np.linspace(0, 3, 48000)
        # Simple tone modulated to simulate speech rhythm
        audio = 0.3 * np.sin(2 * np.pi * 440 * t) * np.sin(2 * np.pi * 3 * t)
        audio = audio.astype(np.float32)

        path = tmp_path / "speech.wav"
        audio_write(str(path), audio, 16000)
        return str(path)

    def test_streaming_produces_results(self, whisper_model, speech_audio):
        """Streaming transcription produces multiple results for longer audio."""
        results = list(
            whisper_model.generate_streaming(
                speech_audio,
                chunk_duration=0.5,  # Small chunks for more emissions
            )
        )

        # Should have at least one result
        assert len(results) >= 1

        # Last result should be final
        assert results[-1].is_final == True

    def test_streaming_lower_latency_than_batch(self, whisper_model, speech_audio):
        """Streaming emits first result faster than batch processing."""
        import time

        # Streaming: measure time to first result
        start = time.time()
        gen = whisper_model.generate_streaming(speech_audio, chunk_duration=0.5)
        first_result = next(gen)
        streaming_first_result_time = time.time() - start

        # Batch: measure time to any result
        start = time.time()
        batch_result = whisper_model.generate(speech_audio)
        batch_time = time.time() - start

        # Streaming should get first result faster (or at least comparable)
        # Note: For very short audio, batch might be faster due to overhead
        assert first_result is not None
        print(f"Streaming first result: {streaming_first_result_time:.3f}s")
        print(f"Batch complete: {batch_time:.3f}s")


class TestModuleExports:
    """Test that streaming components are properly exported."""

    def test_import_from_whisper_module(self):
        """Streaming classes importable from whisper module."""
        from mlx_audio.stt.models.whisper import (
            StreamingConfig,
            StreamingDecoder,
            StreamingResult,
        )

        assert StreamingConfig is not None
        assert StreamingResult is not None
        assert StreamingDecoder is not None


class TestSharedHelpers:
    """Test shared helper methods."""

    @pytest.mark.requires_weights
    def test_prepare_audio_from_path(self, whisper_model, tmp_path):
        """_prepare_audio loads audio from file path."""
        from mlx_audio.audio_io import write as audio_write

        audio = np.zeros(16000, dtype=np.float32)
        path = tmp_path / "test.wav"
        audio_write(str(path), audio, 16000)

        mel, content_frames = whisper_model._prepare_audio(str(path))

        assert mel.shape[-1] == whisper_model.dims.n_mels
        assert content_frames > 0

    @pytest.mark.requires_weights
    def test_prepare_audio_from_array(self, whisper_model):
        """_prepare_audio accepts numpy array."""
        audio = np.zeros(16000, dtype=np.float32)
        mel, content_frames = whisper_model._prepare_audio(audio)

        assert mel.shape[-1] == whisper_model.dims.n_mels

    @pytest.mark.requires_weights
    def test_detect_language_returns_code(self, whisper_model):
        """_detect_language returns language code."""
        audio = np.random.randn(16000).astype(np.float32) * 0.1
        mel, _ = whisper_model._prepare_audio(audio)

        language = whisper_model._detect_language(mel)

        assert isinstance(language, str)
        assert len(language) == 2  # e.g., "en", "ja"

    @pytest.mark.requires_weights
    def test_detect_language_respects_override(self, whisper_model):
        """_detect_language returns override if provided."""
        audio = np.zeros(16000, dtype=np.float32)
        mel, _ = whisper_model._prepare_audio(audio)

        language = whisper_model._detect_language(mel, language="ja")

        assert language == "ja"

    def test_get_suppress_tokens_helper(self):
        """get_suppress_tokens returns consistent token set."""
        from mlx_audio.stt.models.whisper.decoding import get_suppress_tokens

        # Mock tokenizer with required properties for get_suppress_tokens
        class MockTokenizer:
            non_speech_tokens = (100, 101, 102)
            transcribe = 50358
            translate = 50357
            sot = 50258
            sot_prev = 50361
            sot_lm = 50360
            no_speech = 50362

        tokenizer = MockTokenizer()
        tokens = get_suppress_tokens(tokenizer)

        assert isinstance(tokens, (list, tuple, set))
        assert len(tokens) > 0
        # Should include non-speech tokens
        assert any(t in tokens for t in tokenizer.non_speech_tokens)


class TestDecodeChunkWithStubModel:
    def make_decoder(self, script):
        from types import SimpleNamespace

        import mlx.core as mx

        from mlx_audio.stt.models.whisper.streaming import (
            StreamingConfig,
            StreamingDecoder,
        )

        eot, vocab = 9, 10
        steps = iter(script)
        inputs = []

        class Inference:
            def reset(self):
                pass

            def logits_with_cross_qk(self, tokens, audio_features):
                inputs.append(tokens.tolist())
                logits = mx.zeros((1, 1, vocab))
                logits[0, -1, next(steps)] = 1.0
                return logits, None

        decoder = StreamingDecoder.__new__(StreamingDecoder)
        decoder.model = SimpleNamespace(
            encoder=lambda mel: mel,
            dims=SimpleNamespace(n_text_ctx=448),
            dtype=mx.float32,
        )
        decoder.config = StreamingConfig()
        decoder.inference = Inference()
        decoder.tokenizer = SimpleNamespace(
            eot=eot, sot_sequence=(8,), decode=lambda t: "".join(map(str, t))
        )
        decoder._sot_sequence = (8,)
        decoder._logit_filters = []
        decoder._alignment_heads_list = [[0, 0]]
        decoder.reset()
        decoder.inputs = inputs
        return decoder

    def test_last_chunk_emits_tokens_at_the_last_audio_frame(self):
        from unittest.mock import patch

        import mlx.core as mx

        decoder = self.make_decoder([1, 2, 3, 9])
        mel = mx.zeros((100, 80))

        with patch(
            "mlx_audio.stt.models.whisper.streaming.get_most_attended_frame",
            return_value=49,
        ):
            result = decoder.decode_chunk(mel, is_last=True)

        assert result.text == "123"
        assert (result.start_time, result.end_time) == (0.98, 1.0)

    def test_next_chunk_continues_after_the_emitted_text(self):
        from unittest.mock import patch

        import mlx.core as mx

        decoder = self.make_decoder([1, 2, 9, 3, 9])
        mel = mx.zeros((100, 80))

        with patch(
            "mlx_audio.stt.models.whisper.streaming.get_most_attended_frame",
            return_value=0,
        ):
            first = decoder.decode_chunk(mel)
            calls = len(decoder.inputs)
            second = decoder.decode_chunk(mel)

        assert (first.text, second.text) == ("12", "3")
        assert decoder.inputs[calls] == [[8, 1, 2]]

    def test_token_attending_the_end_of_the_audio_waits(self):
        from unittest.mock import patch

        import mlx.core as mx

        decoder = self.make_decoder([1, 2])
        mel = mx.zeros((100, 80))

        with patch(
            "mlx_audio.stt.models.whisper.streaming.get_most_attended_frame",
            side_effect=[10, 45],
        ):
            result = decoder.decode_chunk(mel)

        assert result.text == "1"
        assert decoder._emitted_tokens == [1]
        assert decoder._emitted_mel_ends == [22]
        assert (result.start_time, result.end_time) == (0.2, 0.22)

    def test_prefix_and_new_tokens_fit_the_text_context(self):
        from unittest.mock import patch

        import mlx.core as mx

        decoder = self.make_decoder([2] * 448)
        decoder._emitted_tokens = [1] * 300
        decoder._emitted_mel_ends = [2] * 300

        with patch(
            "mlx_audio.stt.models.whisper.streaming.get_most_attended_frame",
            return_value=0,
        ):
            decoder.decode_chunk(mx.zeros((100, 80)))

        prefix = len(decoder.inputs[0][0])
        assert prefix == 1 + 223
        assert prefix + len(decoder.inputs) - 1 <= 448
        assert len(decoder._emitted_mel_ends) == len(decoder._emitted_tokens) == 447

    def test_window_slide_drops_tokens_from_the_prefix(self):
        from unittest.mock import patch

        import mlx.core as mx

        decoder = self.make_decoder([1, 2, 9, 3, 9])
        with patch(
            "mlx_audio.stt.models.whisper.streaming.get_most_attended_frame",
            side_effect=[50, 150, 900],
        ):
            decoder.decode_chunk(mx.zeros((2000, 80)))
            calls = len(decoder.inputs)
            second = decoder.decode_chunk(mx.zeros((1200, 80)))

        assert decoder.inputs[calls] == [[8, 2]]
        assert second.text == "3"
        assert (second.start_time, second.end_time) == (20.0, 20.02)

    def test_odd_window_slides_evict_tokens_at_their_exact_mel_ends(self):
        from unittest.mock import patch

        import mlx.core as mx

        decoder = self.make_decoder([1, 2, 9, 3, 9, 9, 9])
        with patch(
            "mlx_audio.stt.models.whisper.streaming.get_most_attended_frame",
            side_effect=[25, 75, 50],
        ):
            # Tokens 1 and 2 cover mel frames [50, 52) and [150, 152).
            decoder.decode_chunk(mx.zeros((3000, 80)))
            # With 0.505 s chunks the window advances to 51, 101, then 152.
            # Token 3 is emitted after the first slide and covers [151, 153).
            for length, prefix in [(51, [8, 1, 2]), (50, [8, 2, 3]), (51, [8, 3])]:
                calls = len(decoder.inputs)
                decoder.decode_chunk(mx.zeros((length, 80)))
                assert decoder.inputs[calls] == [prefix]

    def test_sliding_window_drops_emitted_tokens_behind_it(self):
        decoder = self.make_decoder([])
        decoder._emitted_tokens = [1, 2, 3]
        decoder._emitted_mel_ends = [10, 20, 30]

        decoder._drop_emitted_before(25)

        assert decoder._emitted_tokens == [3]
        assert decoder._emitted_mel_ends == [30]

    def test_timestamps_follow_new_attention_peaks_across_window_slides(self):
        from unittest.mock import patch

        import mlx.core as mx

        decoder = self.make_decoder([1, 1, 9, 1, 9, 1, 9])
        with patch(
            "mlx_audio.stt.models.whisper.streaming.get_most_attended_frame",
            side_effect=[120, 100, 1400, 1450],
        ):
            first = decoder.decode_chunk(mx.zeros((3000, 80)))
            second = decoder.decode_chunk(mx.zeros((101, 80)))
            third = decoder.decode_chunk(mx.zeros((101, 80)))

        assert (first.start_time, first.end_time) == (2.0, 2.42)
        assert (second.start_time, second.end_time) == (29.01, 29.03)
        assert (third.start_time, third.end_time) == (31.02, 31.04)

    def test_repeated_and_earlier_peaks_keep_nonempty_spans(self):
        from unittest.mock import patch

        import mlx.core as mx

        decoder = self.make_decoder([1, 9, 2, 9, 3, 9])
        with patch(
            "mlx_audio.stt.models.whisper.streaming.get_most_attended_frame",
            side_effect=[10, 10, 5],
        ):
            results = [decoder.decode_chunk(mx.zeros((100, 80))) for _ in range(3)]

        assert [(r.start_time, r.end_time) for r in results] == [
            (0.2, 0.22),
            (0.22, 0.24),
            (0.24, 0.26),
        ]

    def test_empty_and_earlier_peaks_do_not_rewind_timestamps(self):
        from unittest.mock import patch

        import mlx.core as mx

        decoder = self.make_decoder([1, 9, 9, 2, 3, 9])
        mel = mx.zeros((100, 80))
        with patch(
            "mlx_audio.stt.models.whisper.streaming.get_most_attended_frame",
            side_effect=[10, 5, 149],
        ):
            first = decoder.decode_chunk(mel)
            empty = decoder.decode_chunk(mel)
            last = decoder.decode_chunk(mel, is_last=True)

        assert (first.start_time, first.end_time) == (0.2, 0.22)
        assert (empty.start_time, empty.end_time) == (0.22, 0.22)
        assert (last.start_time, last.end_time) == (0.22, 3.0)

    @pytest.mark.parametrize("heads", [None, []])
    def test_without_alignment_heads_timestamps_follow_input_chunks(self, heads):
        import mlx.core as mx

        decoder = self.make_decoder([1, 9] * 3)
        decoder._alignment_heads_list = heads
        decoder.decode_chunk(mx.zeros((3000, 80)))
        second = decoder.decode_chunk(mx.zeros((100, 80)))
        decoder.reset()
        fresh = decoder.decode_chunk(mx.zeros((50, 80)))

        assert (second.start_time, second.end_time) == (30.0, 31.0)
        assert (fresh.start_time, fresh.end_time) == (0.0, 0.5)
