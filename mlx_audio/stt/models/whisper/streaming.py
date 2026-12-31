"""AlignAtt streaming transcription for Whisper.

This module implements low-latency streaming transcription using the AlignAtt
algorithm, which monitors cross-attention weights to determine when decoded
tokens are stable enough to emit.

Reference: https://arxiv.org/abs/2211.00895 (SimulMT with AlignAtt)
"""

from dataclasses import dataclass
from typing import List, Tuple, Union

import mlx.core as mx


@dataclass
class StreamingConfig:
    """Configuration for AlignAtt streaming transcription.

    Attributes:
        frame_threshold: Number of frames from audio end before emitting tokens.
            Lower = faster but may cut words. Default 25 (~0.5s at 50 tokens/sec).
        min_chunk_duration: Minimum audio duration (seconds) before processing.
        emit_partial: Whether to emit partial (uncommitted) results.
    """

    frame_threshold: int = 25
    min_chunk_duration: float = 0.5
    emit_partial: bool = True


@dataclass
class StreamingResult:
    """Result from streaming transcription.

    Attributes:
        text: Decoded text for this emission.
        tokens: Token IDs that were decoded.
        is_final: True if this is a final (committed) result, False if partial.
        start_time: Start timestamp in seconds.
        end_time: End timestamp in seconds.
        progress: Progress from 0.0 to 1.0 (percentage of audio processed).
        audio_position: Current position in audio (seconds).
        audio_duration: Total audio duration (seconds).
    """

    text: str
    tokens: List[int]
    is_final: bool
    start_time: float
    end_time: float
    progress: float = 0.0
    audio_position: float = 0.0
    audio_duration: float = 0.0


def get_most_attended_frame(
    cross_qk: List[mx.array],
    alignment_heads: Union[mx.array, List[List[int]]],
    *,
    valid_frames: int | None = None,
) -> int:
    """Extract the most attended audio frame from cross-attention weights.

    Uses the same alignment heads as word-level timestamps (timing.py).

    Args:
        cross_qk: List of cross-attention weights per layer.
                  Each element shape: [batch, n_heads, seq_len, audio_frames]
        alignment_heads: Array or list of [layer, head] pairs to use for alignment.
        valid_frames: Limit the peak search to this many encoder frames.

    Returns:
        Frame index that receives highest average attention for the last token.
    """
    if valid_frames == 0:
        return 0
    if hasattr(alignment_heads, "tolist"):
        heads_list = alignment_heads.tolist()
    else:
        heads_list = alignment_heads
    weights = mx.stack(
        [cross_qk[layer][0, head, -1, :valid_frames] for layer, head in heads_list]
    )

    avg_attention = weights.mean(axis=0)
    most_attended = int(mx.argmax(avg_attention).item())

    return most_attended


def should_emit(
    most_attended_frame: int, content_frames: int, config: StreamingConfig
) -> bool:
    """Determine if tokens should be emitted based on AlignAtt algorithm.

    The AlignAtt insight: when cross-attention focuses near the end of
    available audio, the model has "seen enough" to emit stable tokens.

    Args:
        most_attended_frame: Frame index with highest attention for last token.
        content_frames: Total number of audio frames available.
        config: Streaming configuration with frame_threshold.

    Returns:
        True if tokens should be emitted (attention near audio end).
    """
    distance_to_end = content_frames - most_attended_frame
    return distance_to_end <= config.frame_threshold


class StreamingDecoder:
    """AlignAtt-based streaming decoder for Whisper.

    This decoder accumulates audio over time and monitors cross-attention weights
    during token generation to determine when tokens are stable enough to emit,
    enabling low-latency streaming transcription.

    The key insight is that we accumulate mel spectrograms across chunks rather
    than processing each chunk independently. This allows the model to maintain
    context as more audio arrives.
    """

    def __init__(
        self,
        model,
        config: StreamingConfig = None,
        language: str = None,
        task: str = "transcribe",
    ):
        """Initialize streaming decoder.

        Args:
            model: Loaded Whisper model instance.
            config: Streaming configuration. Uses defaults if None.
            language: Language code (e.g., 'en'). Auto-detected if None.
            task: "transcribe" or "translate" (to English).
        """
        from mlx_audio.stt.models.whisper.decoding import (
            Inference,
            SuppressBlank,
            SuppressTokens,
            get_suppress_tokens,
        )

        self.model = model
        self.config = config or StreamingConfig()
        self.inference = Inference(model)
        self.tokenizer = model.get_tokenizer(language=language or "en", task=task)
        self.reset()

        # Cache alignment heads as a Python list to avoid per-token tolist() synchronization stalls
        self._alignment_heads_list = None
        if (
            hasattr(self.model, "alignment_heads")
            and self.model.alignment_heads is not None
        ):
            self._alignment_heads_list = self.model.alignment_heads.tolist()

        # Use sot_sequence with notimestamps for text-only output
        self._sot_sequence = self.tokenizer.sot_sequence_including_notimestamps

        # Use shared helper for suppress tokens
        suppress_tokens = set(get_suppress_tokens(self.tokenizer))
        # Don't suppress notimestamps since we need it in sot sequence
        suppress_tokens.discard(self.tokenizer.no_timestamps)

        # Initialize logit filters
        self._sample_begin = len(self._sot_sequence)
        self._logit_filters = [
            SuppressBlank(self.tokenizer, self._sample_begin, model.dims.n_vocab),
            SuppressTokens(list(suppress_tokens), model.dims.n_vocab),
        ]

    def reset(self):
        """Reset decoder state for new transcription session."""
        self.inference.reset()
        self._emitted_tokens = []
        self._emitted_mel_ends = []
        self._mel_offset = 0
        self._last_end_mel = 0
        self._pending_tokens = []
        self._accumulated_mel = None

    def _drop_emitted_before(self, mel_offset: int):
        drop = next(
            (i for i, end in enumerate(self._emitted_mel_ends) if end > mel_offset),
            len(self._emitted_mel_ends),
        )
        self._emitted_tokens = self._emitted_tokens[drop:]
        self._emitted_mel_ends = self._emitted_mel_ends[drop:]

    def _take_new_tokens(
        self, text_tokens: List[int], is_last: bool
    ) -> Tuple[List[int], str]:
        new_tokens = text_tokens[len(self._emitted_tokens) :]
        text = self.tokenizer.decode(new_tokens)
        while not is_last and new_tokens and text.endswith("\ufffd"):
            new_tokens = new_tokens[:-1]
            text = self.tokenizer.decode(new_tokens)
        self._emitted_tokens = text_tokens[
            : len(self._emitted_tokens) + len(new_tokens)
        ]
        return new_tokens, text

    def decode_chunk(self, mel: mx.array, is_last: bool = False) -> StreamingResult:
        """Decode an audio chunk using AlignAtt streaming.

        Audio is accumulated across chunks to maintain context. The AlignAtt
        algorithm determines when tokens are stable enough to emit based on
        cross-attention weights.

        Args:
            mel: Mel spectrogram of audio chunk, shape [n_frames, n_mels].
            is_last: True if this is the final chunk (emit all remaining).

        Returns:
            StreamingResult with decoded text and metadata.
        """
        from mlx_audio.stt.models.whisper.audio import (
            FRAMES_PER_SECOND,
            N_FRAMES,
            pad_or_trim,
        )

        # Accumulate mel spectrogram across chunks
        if self._accumulated_mel is None:
            self._accumulated_mel = mel
        else:
            self._accumulated_mel = mx.concatenate([self._accumulated_mel, mel], axis=0)

        # Trim to max 30 seconds if accumulated too much (sliding window)
        if self._accumulated_mel.shape[0] > N_FRAMES:
            trimmed = self._accumulated_mel.shape[0] - N_FRAMES
            self._accumulated_mel = self._accumulated_mel[-N_FRAMES:]
            self._mel_offset += trimmed
            self._drop_emitted_before(self._mel_offset)

        # Reset KV cache for fresh decoding of accumulated audio
        self.inference.reset()

        # Pad mel to required size for encoder
        mel_padded = pad_or_trim(self._accumulated_mel, N_FRAMES, axis=-2)

        # Add batch dimension if needed
        if mel_padded.ndim == 2:
            mel_padded = mel_padded[None, :]

        # Encode audio
        audio_features = self.model.encoder(mel_padded.astype(self.model.dtype))
        window_length = self._accumulated_mel.shape[0]
        content_frames = window_length // 2  # Encoder has stride 2
        # A peak in padding tells AlignAtt to wait. On the final chunk we
        # must emit, so time tokens using only frames that overlap real audio.
        valid_frames = (window_length + 1) // 2 if is_last else None

        n_text_ctx = self.model.dims.n_text_ctx
        excess = len(self._emitted_tokens) - (n_text_ctx // 2 - 1)
        if excess > 0:
            self._emitted_tokens = self._emitted_tokens[excess:]
            self._emitted_mel_ends = self._emitted_mel_ends[excess:]
        prefix_len = len(self._sot_sequence) + len(self._emitted_tokens)
        tokens = mx.array([list(self._sot_sequence) + self._emitted_tokens])
        frames = []

        # Decode loop with AlignAtt
        # First iteration: pass all initial tokens; subsequent: only last token
        first_iteration = True
        for _ in range(min(n_text_ctx // 2, n_text_ctx - prefix_len)):
            inputs = tokens if first_iteration else tokens[:, -1:]
            first_iteration = False

            logits, cross_qk = self.inference.logits_with_cross_qk(
                inputs,
                audio_features,
            )

            # Apply logit filters to suppress non-speech and special tokens
            filtered_logits = logits[:, -1]
            for logit_filter in self._logit_filters:
                filtered_logits = logit_filter.apply(filtered_logits[None, :], tokens)[
                    0
                ]

            # Get next token from filtered logits
            next_token = int(mx.argmax(filtered_logits, axis=-1).item())

            if next_token == self.tokenizer.eot:
                break

            tokens = mx.concatenate([tokens, mx.array([[next_token]])], axis=-1)

            # Check AlignAtt condition (only if we have alignment heads)
            if not self._alignment_heads_list:
                frames.append(0)
                continue

            most_attended = get_most_attended_frame(
                cross_qk, self._alignment_heads_list, valid_frames=valid_frames
            )
            frames.append(most_attended)

            if not is_last and should_emit(most_attended, content_frames, self.config):
                tokens = tokens[:, :-1]
                frames.pop()
                break

        # Extract text tokens (excluding special tokens)
        generated = [
            (t, f)
            for t, f in zip(tokens[0, prefix_len:].tolist(), frames)
            if t < self.tokenizer.eot and t not in self.tokenizer.sot_sequence
        ]
        text_tokens = self._emitted_tokens + [t for t, _ in generated]

        # Calculate what's new since last emission
        new_tokens, text = self._take_new_tokens(text_tokens, is_last)
        new_frames = [f for _, f in generated[: len(new_tokens)]]

        start = self._last_end_mel
        if new_frames:
            audio_end = self._mel_offset + window_length
            # Store exclusive ends in absolute mel frames so odd window slides
            # keep a token until both halves of its encoder frame have left.
            mel_ends = [
                min(audio_end, self._mel_offset + 2 * (f + 1)) for f in new_frames
            ]
            self._emitted_mel_ends.extend(mel_ends)
            if not self._alignment_heads_list:
                start = max(self._mel_offset, audio_end - mel.shape[0])
                end = audio_end
            else:
                last_frame = max(0, (window_length - 1) // 2)
                first = min(min(new_frames), last_frame)
                start = max(start, self._mel_offset + 2 * first)
                peak_end = max(mel_ends)
                end = min(audio_end, max(start + 2, peak_end))
            self._last_end_mel = max(start, end)

        return StreamingResult(
            text=text,
            tokens=new_tokens,
            is_final=is_last,
            start_time=start / FRAMES_PER_SECOND,
            end_time=self._last_end_mel / FRAMES_PER_SECOND,
        )
