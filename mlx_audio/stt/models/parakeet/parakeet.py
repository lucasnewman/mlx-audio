import json
import warnings
from dataclasses import dataclass
from itertools import takewhile
from pathlib import Path
from typing import Callable, Generator, List, Optional, Union

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import hf_hub_download
from mlx.utils import tree_flatten, tree_unflatten
from tqdm import tqdm

from mlx_audio.stt.models.nemo.alignment import (
    AlignedResult,
    AlignedToken,
    merge_longest_common_subsequence,
    merge_longest_contiguous,
    sentences_to_result,
    tokens_to_sentences,
)
from mlx_audio.stt.models.parakeet import tokenizer
from mlx_audio.stt.models.parakeet.audio import PreprocessArgs, log_mel_spectrogram
from mlx_audio.stt.models.parakeet.conformer import Conformer, ConformerArgs
from mlx_audio.stt.models.parakeet.ctc import (
    AuxCTCArgs,
    ConvASRDecoder,
    ConvASRDecoderArgs,
)
from mlx_audio.stt.models.parakeet.rnnt import (
    JointArgs,
    JointNetwork,
    PredictArgs,
    PredictNetwork,
)
from mlx_audio.stt.utils import load_audio
from mlx_audio.utils import from_dict


@dataclass
class TDTDecodingArgs:
    model_type: str
    durations: list[int]
    greedy: dict | None


@dataclass
class RNNTDecodingArgs:
    greedy: dict | None


@dataclass
class CTCDecodingArgs:
    greedy: dict | None


@dataclass
class ParakeetTDTArgs:
    preprocessor: PreprocessArgs
    encoder: ConformerArgs
    decoder: PredictArgs
    joint: JointArgs
    decoding: TDTDecodingArgs


@dataclass
class ParakeetRNNTArgs:
    preprocessor: PreprocessArgs
    encoder: ConformerArgs
    decoder: PredictArgs
    joint: JointArgs
    decoding: RNNTDecodingArgs


@dataclass
class ParakeetCTCArgs:
    preprocessor: PreprocessArgs
    encoder: ConformerArgs
    decoder: ConvASRDecoderArgs
    decoding: CTCDecodingArgs


@dataclass
class ParakeetTDTCTCArgs(ParakeetTDTArgs):
    aux_ctc: AuxCTCArgs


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
        language: Language code (e.g., "en").
    """

    text: str
    tokens: List[int]
    is_final: bool
    start_time: float
    end_time: float
    progress: float = 0.0
    audio_position: float = 0.0
    audio_duration: float = 0.0
    language: str = "en"


class ModelConfig:
    """Config wrapper for Parakeet models."""

    def __init__(self, config: dict):
        self._config = config

    @classmethod
    def from_dict(cls, config: dict) -> "ModelConfig":
        # Ensure model_type is present so downstream tools (e.g. omlx model
        # discovery) can identify this as a Parakeet STT model without relying
        # solely on directory-name heuristics.  NeMo-format config.json files
        # omit this field; we inject it here if absent.
        if "model_type" not in config:
            config = {**config, "model_type": "parakeet"}
        return cls(config)


class Model(nn.Module):
    def __new__(cls, config):
        # If config is a ModelConfig wrapper, use from_config factory
        if isinstance(config, ModelConfig):
            return cls.from_config(config._config)
        # Otherwise proceed with normal instantiation
        return super().__new__(cls)

    def __init__(self, preprocess_args: PreprocessArgs):
        # Skip init if already initialized via from_config
        if hasattr(self, "preprocessor_config"):
            return
        super().__init__()

        self.preprocessor_config = preprocess_args

    def decode(self, mel: mx.array) -> list[AlignedResult]:
        """
        Decode mel spectrograms to produce transcriptions with the Parakeet model.
        Handles batches and single input. Uses greedy decoding.
        mel: [batch, sequence, mel_dim] or [sequence, mel_dim]
        """
        raise NotImplementedError

    def _log_mel_spectrogram(self, audio_data: mx.array) -> mx.array:
        return log_mel_spectrogram(audio_data, self.preprocessor_config)

    def decode_chunk(
        self, audio_data: mx.array, verbose: bool = False
    ) -> AlignedResult:
        mel = self._log_mel_spectrogram(audio_data)
        result = self.decode(mel)[0]
        if verbose:
            print(result.text)
        return result

    def generate(
        self,
        audio: Union[str, Path, mx.array],
        *,
        dtype: mx.Dtype = mx.bfloat16,
        chunk_duration: Optional[float] = None,
        overlap_duration: Optional[float] = None,
        chunk_callback: Optional[Callable] = None,
        stream: bool = False,
        batch_size: Optional[int] = None,
        **kwargs,
    ) -> AlignedResult | Generator[StreamingResult, None, None]:
        """
        Transcribe audio, with optional chunking for long files.

        Args:
            audio: Path to audio file (str/Path), or audio waveform (mx.array)
            dtype: Data type for processing
            chunk_duration: Optional chunk duration in seconds. Defaults to no
                chunking for non-streaming and 5.0s for streaming.
            overlap_duration: Optional overlap between chunks in seconds.
                Defaults to 2.0s for non-streaming chunking and 1.0s for
                streaming.
            chunk_callback: Called with (end_sample, total_samples) after each
                chunk is decoded and merged into the transcript.
            stream: If True, yields streaming results instead of returning final result
            batch_size: Chunks decoded together when chunking (default 1). All
                chunks but the last have the same length, so a batch needs no
                padding.

        Returns:
            Transcription result with aligned tokens and sentences, or a generator of StreamingResult if stream=True
        """

        kwargs.pop("max_tokens", None)
        kwargs.pop("generation_stream", None)
        verbose = kwargs.pop("verbose", False)
        batch_size = 1 if batch_size is None else batch_size
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")

        if stream:
            return self.stream_generate(
                audio,
                dtype=dtype,
                chunk_duration=5.0 if chunk_duration is None else chunk_duration,
                overlap_duration=1.0 if overlap_duration is None else overlap_duration,
                verbose=verbose,
                **kwargs,
            )

        # Handle different audio input types
        if isinstance(audio, (str, Path)):
            audio_data = load_audio(
                audio, self.preprocessor_config.sample_rate, dtype=dtype
            )
        else:
            # mx.array input
            audio_data = audio.astype(dtype) if audio.dtype != dtype else audio

        if chunk_duration is None:
            return self.decode_chunk(audio_data, verbose)

        overlap_duration = 2.0 if overlap_duration is None else overlap_duration

        if overlap_duration >= chunk_duration:
            raise ValueError(
                f"overlap_duration ({overlap_duration}s) must be less than "
                f"chunk_duration ({chunk_duration}s)."
            )

        audio_length_seconds = len(audio_data) / self.preprocessor_config.sample_rate

        if audio_length_seconds <= chunk_duration:
            return self.decode_chunk(audio_data, verbose)

        chunk_samples = int(chunk_duration * self.preprocessor_config.sample_rate)
        overlap_samples = int(overlap_duration * self.preprocessor_config.sample_rate)

        spans = []
        for start in range(0, len(audio_data), chunk_samples - overlap_samples):
            end = min(start + chunk_samples, len(audio_data))
            spans.append((start, end))
            if end == len(audio_data):
                break

        # Consecutive chunks of equal length (all but usually the last) are
        # decoded together.
        batches = []
        for start, end in spans:
            last = batches[-1] if batches else None
            if (
                last is not None
                and len(last) < batch_size
                and last[0][1] - last[0][0] == end - start
            ):
                last.append((start, end))
            else:
                batches.append([(start, end)])

        all_tokens = []
        progress = tqdm(total=len(spans), disable=not verbose)
        for batch in batches:
            mel = mx.concatenate(
                [
                    self._log_mel_spectrogram(audio_data[start:end])
                    for start, end in batch
                ]
            )
            batch_results = self.decode(mel)

            for (start, end), chunk_result in zip(batch, batch_results):
                chunk_offset = start / self.preprocessor_config.sample_rate
                for sentence in chunk_result.sentences:
                    for token in sentence.tokens:
                        token.start += chunk_offset
                        token.end = token.start + token.duration

                chunk_tokens = []
                for sentence in chunk_result.sentences:
                    chunk_tokens.extend(sentence.tokens)

                if all_tokens:
                    try:
                        all_tokens = merge_longest_contiguous(
                            all_tokens, chunk_tokens, overlap_duration=overlap_duration
                        )
                    except RuntimeError:
                        all_tokens = merge_longest_common_subsequence(
                            all_tokens, chunk_tokens, overlap_duration=overlap_duration
                        )
                else:
                    all_tokens = chunk_tokens

                if chunk_callback is not None:
                    chunk_callback(end, len(audio_data))
            progress.update(len(batch))
        progress.close()

        result = sentences_to_result(tokens_to_sentences(all_tokens))

        # Clear cache after each segment to avoid memory leaks
        mx.clear_cache()

        if verbose:
            print(result.text)
            print("\n\033[94mSegments:\033[0m")
            if hasattr(result, "segments"):
                print(result.segments)
            elif hasattr(result, "tokens"):
                print(result.tokens)
            else:
                print(result)

        return result

    def stream_generate(
        self,
        audio: Union[str, Path, mx.array],
        *,
        dtype: mx.Dtype = mx.bfloat16,
        chunk_duration: float = 5.0,
        overlap_duration: float = 1.0,
        verbose: bool = False,
        **kwargs,
    ) -> Generator[StreamingResult, None, None]:
        """
        Transcribe audio with streaming output, yielding results as chunks are processed.

        Args:
            audio: Path to audio file (str/Path), or audio waveform (mx.array)
            dtype: Data type for processing
            chunk_duration: Duration of each chunk in seconds (default 5.0)
            overlap_duration: Overlap between chunks in seconds (default 1.0)
            verbose: Show progress bar

        Yields:
            StreamingResult objects with partial/final transcriptions.

        Example:
            >>> for result in model.stream_generate("audio.wav"):
            ...     print(f"[{'FINAL' if result.is_final else 'partial'}] {result.text}")
        """

        # Handle different audio input types
        if isinstance(audio, (str, Path)):
            audio_data = load_audio(
                audio, self.preprocessor_config.sample_rate, dtype=dtype
            )
        else:
            # mx.array input
            audio_data = audio.astype(dtype) if audio.dtype != dtype else audio

        sample_rate = self.preprocessor_config.sample_rate
        total_samples = len(audio_data)
        audio_duration = total_samples / sample_rate

        if overlap_duration >= chunk_duration:
            raise ValueError(
                f"overlap_duration ({overlap_duration}s) must be less than "
                f"chunk_duration ({chunk_duration}s)."
            )

        chunk_samples = int(chunk_duration * sample_rate)
        overlap_samples = int(overlap_duration * sample_rate)
        step_samples = chunk_samples - overlap_samples

        all_tokens = []
        previous_text = ""
        previous_token_count = 0
        end_time = 0.0

        for start in tqdm(
            range(0, total_samples, step_samples),
            disable=not verbose,
            desc="Streaming",
        ):
            end = min(start + chunk_samples, total_samples)
            is_last = end >= total_samples

            chunk_audio = audio_data[start:end]
            chunk_mel = self._log_mel_spectrogram(chunk_audio)

            chunk_result = self.decode(chunk_mel)[0]

            # Adjust timestamps for chunk offset
            chunk_offset = start / sample_rate
            for sentence in chunk_result.sentences:
                for token in sentence.tokens:
                    token.start += chunk_offset
                    token.end = token.start + token.duration

            chunk_tokens = []
            for sentence in chunk_result.sentences:
                chunk_tokens.extend(sentence.tokens)

            # Merge with previous tokens
            if all_tokens:
                try:
                    all_tokens = merge_longest_contiguous(
                        all_tokens, chunk_tokens, overlap_duration=overlap_duration
                    )
                except RuntimeError:
                    all_tokens = merge_longest_common_subsequence(
                        all_tokens, chunk_tokens, overlap_duration=overlap_duration
                    )
            else:
                all_tokens = chunk_tokens

            settled_tokens = (
                all_tokens
                if is_last
                else list(
                    takewhile(
                        lambda token: token.end
                        <= (start + step_samples) / sample_rate - overlap_duration,
                        all_tokens,
                    )
                )
            )

            # Build current result
            current_result = sentences_to_result(tokens_to_sentences(settled_tokens))
            accumulated_text = current_result.text

            # Calculate new text since last emission
            new_text = accumulated_text[len(previous_text) :]
            previous_text = accumulated_text

            # Calculate progress
            progress = end / total_samples
            audio_position = end / sample_rate

            # Standalone spaces can settle before the next word. They separate
            # words in the transcript but should not advance the timestamps.
            new_tokens = [
                t for t in settled_tokens[previous_token_count:] if t.text.strip()
            ]
            previous_token_count = len(settled_tokens)
            if new_tokens:
                start_time = new_tokens[0].start
                end_time = new_tokens[-1].end
            else:
                start_time = end_time

            # Get token IDs
            token_ids = [t.id for t in all_tokens]

            yield StreamingResult(
                text=new_text,
                tokens=token_ids,
                is_final=is_last,
                start_time=start_time,
                end_time=end_time,
                progress=progress,
                audio_position=audio_position,
                audio_duration=audio_duration,
                language="en",
            )

            # Clear cache after each chunk
            mx.clear_cache()

            if is_last:
                break

    @classmethod
    def from_config(cls, config: dict):
        """Loads model from config (randomized weights)"""
        if "encoder_config" in config and "durations" in config:
            from .redux import ParakeetRedux

            model = ParakeetRedux(config)
        elif (
            config.get("target")
            == "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel"
            and config.get("model_defaults", {}).get("tdt_durations") is not None
        ):
            cfg = from_dict(ParakeetTDTArgs, config)
            model = ParakeetTDT(cfg)
        elif (
            config.get("target")
            == "nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models.EncDecHybridRNNTCTCBPEModel"
            and config.get("model_defaults", {}).get("tdt_durations") is not None
        ):
            cfg = from_dict(ParakeetTDTCTCArgs, config)
            model = ParakeetTDTCTC(cfg)
        elif (
            config.get("target")
            == "nemo.collections.asr.models.rnnt_bpe_models.EncDecRNNTBPEModel"
            and config.get("model_defaults", {}).get("tdt_durations") is None
        ):
            cfg = from_dict(ParakeetRNNTArgs, config)
            model = ParakeetRNNT(cfg)
        elif (
            config.get("target")
            == "nemo.collections.asr.models.ctc_bpe_models.EncDecCTCModelBPE"
        ):
            cfg = from_dict(ParakeetCTCArgs, config)
            model = ParakeetCTC(cfg)
        else:
            raise ValueError("Model is not supported yet!")

        model.eval()  # prevents layernorm not computing correctly on inference!

        return model

    @classmethod
    def from_pretrained(cls, path_or_hf_repo: str, *, dtype: mx.Dtype = mx.bfloat16):
        """
        Loads model from Hugging Face or local directory.

        .. deprecated::
            Use `mlx_audio.stt.load()` instead. This method will be removed in a future version.
        """
        warnings.warn(
            "Model.from_pretrained() is deprecated. Use mlx_audio.stt.load() instead.",
            DeprecationWarning,
            stacklevel=2,
        )

        try:
            config = json.load(
                open(hf_hub_download(path_or_hf_repo, "config.json"), "r")
            )
            weight = hf_hub_download(path_or_hf_repo, "model.safetensors")
        except Exception:
            config = json.load(open(Path(path_or_hf_repo) / "config.json", "r"))
            weight = str(Path(path_or_hf_repo) / "model.safetensors")

        model = cls.from_config(config)
        model.load_weights(weight)

        # cast dtype
        curr_weights = dict(tree_flatten(model.parameters()))
        curr_weights = [(k, v.astype(dtype)) for k, v in curr_weights.items()]
        model.update(tree_unflatten(curr_weights))

        return model


class ParakeetTDT(Model):
    def __init__(self, args: ParakeetTDTArgs):
        # Skip init if already initialized via from_config
        if hasattr(self, "preprocessor_config"):
            return
        super().__init__(args.preprocessor)

        assert args.decoding.model_type == "tdt", "Model must be a TDT model"

        self.encoder_config = args.encoder

        self.vocabulary = args.joint.vocabulary
        self.durations = args.decoding.durations
        self.blank_id = len(self.vocabulary)
        self.max_symbols: int | None = (
            args.decoding.greedy.get("max_symbols", None)
            if args.decoding.greedy
            else None
        )

        self.encoder = Conformer(args.encoder)
        self.decoder = PredictNetwork(args.decoder)
        self.joint = JointNetwork(args.joint)
        self._compiled_tdt_step = mx.compile(self._tdt_step)

    def _make_initial_decoder_state(
        self, batch_size: int, dtype: mx.Dtype
    ) -> tuple[mx.array, mx.array]:
        dec_rnn = self.decoder.prediction["dec_rnn"]
        shape = (dec_rnn.num_layers, batch_size, dec_rnn.hidden_size)
        zeros = mx.zeros(shape, dtype=dtype)
        return zeros, zeros

    def _tdt_step(
        self,
        feature: mx.array,
        current_token: mx.array,
        hidden: mx.array,
        cell: mx.array,
    ) -> tuple[mx.array, mx.array, mx.array, mx.array]:
        embedded = self.decoder.prediction["embed"](current_token)
        blank_mask = mx.expand_dims(current_token == self.blank_id, axis=-1)
        embedded = mx.where(blank_mask, mx.zeros_like(embedded), embedded)

        decoder_output, (hidden_out, cell_out) = self.decoder.prediction["dec_rnn"](
            embedded, (hidden, cell)
        )
        decoder_output = decoder_output.astype(feature.dtype)
        hidden_out = hidden_out.astype(feature.dtype)
        cell_out = cell_out.astype(feature.dtype)

        joint_output = self.joint(feature, decoder_output)[:, 0, 0]
        pred_token = mx.argmax(joint_output[:, : self.blank_id + 1], axis=-1).astype(
            mx.int32
        )
        decision = mx.argmax(joint_output[:, self.blank_id + 1 :], axis=-1).astype(
            mx.int32
        )
        return pred_token, decision, hidden_out, cell_out

    # Greedy decoding steps queued between checks for finished clips. Each check
    # waits for the GPU, so checking every step leaves it idle; finished clips
    # keep stepping (masked) until the next check.
    decode_steps_per_sync: int = 8

    def decode(
        self, mel: mx.array, lengths: mx.array | None = None
    ) -> list[AlignedResult]:
        """
        Greedy TDT decoding of one clip or a padded batch of clips.
        mel: [batch, sequence, mel_dim] or [sequence, mel_dim]
        lengths: [batch] mel frames in each clip, before padding. Pass it for a
            padded batch: the encoder then masks the padding, so each clip
            decodes as it would on its own.
        """
        if mel.ndim == 2:
            mel = mx.expand_dims(mel, 0)

        if lengths is None:
            features, lengths = self.encoder(mel)
        else:
            # Match the encoder's own default length for a clip on its own.
            lengths = lengths - int(self.encoder_config.mask_padding)
            features, lengths = self.encoder(mel, lengths, mask_padding=True)
        mx.eval(features, lengths)

        return self._greedy_decode(features, lengths)

    def _greedy_decode(
        self, features: mx.array, lengths: mx.array
    ) -> list[AlignedResult]:
        """Decode all clips together. Each clip keeps its own frame position,
        token and decoder state; a clip stops changing once it passes its
        length. Per clip, the rules are those of NeMo's greedy TDT search."""
        steps_per_sync = self.decode_steps_per_sync
        if steps_per_sync <= 0:
            raise ValueError("decode_steps_per_sync must be positive")

        batch_size, num_frames = features.shape[:2]
        if num_frames == 0:
            return [
                sentences_to_result(tokens_to_sentences([])) for _ in range(batch_size)
            ]

        lengths = lengths.astype(mx.int32)
        durations = mx.array(self.durations, dtype=mx.int32)
        time = mx.zeros((batch_size,), dtype=mx.int32)
        new_symbols = mx.zeros((batch_size,), dtype=mx.int32)
        last_token = mx.full((batch_size,), self.blank_id, dtype=mx.int32)
        hidden, cell = self._make_initial_decoder_state(batch_size, features.dtype)
        steps = []  # (token, frame, duration, emitted) for every step, each [batch]

        def step():
            nonlocal time, new_symbols, last_token, hidden, cell
            active = time < lengths
            frame = mx.minimum(time, num_frames - 1)
            feature = mx.take_along_axis(features, frame[:, None, None], axis=1)
            token, decision, next_hidden, next_cell = self._compiled_tdt_step(
                feature, last_token[:, None], hidden, cell
            )
            duration = durations[decision]
            emitted = active & (token != self.blank_id)
            steps.append((token, time, duration, emitted))

            # The prediction network only moves on when a token is emitted.
            keep = emitted[None, :, None]
            hidden = mx.where(keep, next_hidden, hidden)
            cell = mx.where(keep, next_cell, cell)
            last_token = mx.where(emitted, token, last_token)

            # Zero-duration emissions stay on the frame, at most max_symbols
            # times in a row before being forced one frame ahead.
            count = new_symbols + 1
            stay = duration == 0
            if self.max_symbols is not None:
                forced = stay & (count >= self.max_symbols)
                stay = stay & ~forced
                duration = duration + forced.astype(mx.int32)
            time = mx.where(active, time + duration, time)
            new_symbols = mx.where(active & stay, count, 0)

        # Queue the next block of steps before reading whether the last block
        # finished, so the GPU never waits for Python.
        previous_done = None
        while True:
            for _ in range(steps_per_sync):
                step()
            done = mx.logical_not(mx.any(time < lengths))
            mx.async_eval(done, time, new_symbols, last_token, hidden, cell)
            if previous_done is not None and previous_done.item():
                break
            previous_done = done

        columns = [mx.stack(column, axis=1) for column in zip(*steps)]
        mx.eval(columns)
        tokens, frames, step_durations, emitted = (c.tolist() for c in columns)

        results = []
        for b in range(batch_size):
            hypothesis = []
            for token, frame, duration, emit in zip(
                tokens[b], frames[b], step_durations[b], emitted[b]
            ):
                if not emit or tokenizer.is_special_token(token, self.vocabulary):
                    continue
                hypothesis.append(
                    AlignedToken(
                        token,
                        start=frame
                        * self.encoder_config.subsampling_factor
                        / self.preprocessor_config.sample_rate
                        * self.preprocessor_config.hop_length,
                        duration=duration
                        * self.encoder_config.subsampling_factor
                        / self.preprocessor_config.sample_rate
                        * self.preprocessor_config.hop_length,
                        text=tokenizer.decode([token], self.vocabulary),
                    )
                )
            results.append(sentences_to_result(tokens_to_sentences(hypothesis)))

        return results


class ParakeetRNNT(Model):
    def __init__(self, args: ParakeetRNNTArgs):
        # Skip init if already initialized via from_config
        if hasattr(self, "preprocessor_config"):
            return
        super().__init__(args.preprocessor)

        self.encoder_config = args.encoder

        self.vocabulary = args.joint.vocabulary
        self.max_symbols: int | None = (
            args.decoding.greedy.get("max_symbols", None)
            if args.decoding.greedy
            else None
        )

        self.encoder = Conformer(args.encoder)
        self.decoder = PredictNetwork(args.decoder)
        self.joint = JointNetwork(args.joint)

    def decode(self, mel: mx.array) -> list[AlignedResult]:
        """
        Generate with skip token logic for the Parakeet model, handling batches and single input. Uses greedy decoding.
        mel: [batch, sequence, mel_dim] or [sequence, mel_dim]
        """
        batch_size: int = mel.shape[0]
        if len(mel.shape) == 2:
            batch_size = 1
            mel = mx.expand_dims(mel, 0)

        batch_features, lengths = self.encoder(mel)
        mx.eval(batch_features, lengths)

        results = []
        for b in range(batch_size):
            features = batch_features[b : b + 1]
            max_length = int(lengths[b])

            last_token = len(self.vocabulary)
            hypothesis = []

            time = 0
            new_symbols = 0
            decoder_hidden = None

            decoder_output = None

            while time < max_length:
                feature = features[:, time : time + 1]

                if decoder_output is None:
                    current_token = (
                        mx.array([[last_token]], dtype=mx.int32)
                        if last_token != len(self.vocabulary)
                        else None
                    )
                    decoder_output, (hidden, cell) = self.decoder(
                        current_token, decoder_hidden
                    )
                    decoder_output = decoder_output.astype(feature.dtype)
                    proposed_decoder_hidden = (
                        hidden.astype(feature.dtype),
                        cell.astype(feature.dtype),
                    )

                joint_output = self.joint(feature, decoder_output)

                pred_token = mx.argmax(joint_output)

                if pred_token != len(self.vocabulary):
                    last_token = int(pred_token)
                    decoder_hidden = proposed_decoder_hidden
                    decoder_output = None
                    if not tokenizer.is_special_token(last_token, self.vocabulary):
                        hypothesis.append(
                            AlignedToken(
                                last_token,
                                start=time
                                * self.encoder_config.subsampling_factor
                                / self.preprocessor_config.sample_rate
                                * self.preprocessor_config.hop_length,
                                duration=1
                                * self.encoder_config.subsampling_factor
                                / self.preprocessor_config.sample_rate
                                * self.preprocessor_config.hop_length,
                                text=tokenizer.decode([last_token], self.vocabulary),
                            )
                        )

                    new_symbols += 1
                    if self.max_symbols is not None and self.max_symbols <= new_symbols:
                        time += 1
                        new_symbols = 0
                else:
                    time += 1
                    new_symbols = 0

            result = sentences_to_result(tokens_to_sentences(hypothesis))
            results.append(result)

        return results


class ParakeetCTC(Model):
    def __init__(self, args: ParakeetCTCArgs):
        # Skip init if already initialized via from_config
        if hasattr(self, "preprocessor_config"):
            return
        super().__init__(args.preprocessor)

        self.encoder_config = args.encoder

        self.vocabulary = args.decoder.vocabulary

        self.encoder = Conformer(args.encoder)
        self.decoder = ConvASRDecoder(args.decoder)

    def decode(self, mel: mx.array) -> list[AlignedResult]:
        """
        Generate with CTC decoding for the Parakeet model, handling batches and single input. Uses greedy decoding.
        mel: [batch, sequence, mel_dim] or [sequence, mel_dim]
        """
        batch_size: int = mel.shape[0]
        if len(mel.shape) == 2:
            batch_size = 1
            mel = mx.expand_dims(mel, 0)

        batch_features, lengths = self.encoder(mel)
        logits = self.decoder(batch_features)
        mx.eval(logits, lengths)

        results = []
        for b in range(batch_size):
            features_len = int(lengths[b])
            predictions = logits[b, :features_len]
            best_tokens = mx.argmax(predictions, axis=1)

            hypothesis = []
            token_boundaries = []
            prev_token = -1
            prev_frame = -1

            for t, token_id in enumerate(best_tokens):
                token_idx = int(token_id)

                # A blank between two equal labels makes them separate tokens
                repeated = token_idx == prev_frame
                prev_frame = token_idx
                if repeated or token_idx == len(self.vocabulary):
                    continue

                if prev_token != -1 and not tokenizer.is_special_token(
                    prev_token, self.vocabulary
                ):
                    token_start_time = (
                        token_boundaries[-1][0]
                        * self.encoder_config.subsampling_factor
                        / self.preprocessor_config.sample_rate
                        * self.preprocessor_config.hop_length
                    )

                    token_end_time = (
                        t
                        * self.encoder_config.subsampling_factor
                        / self.preprocessor_config.sample_rate
                        * self.preprocessor_config.hop_length
                    )

                    token_duration = token_end_time - token_start_time

                    hypothesis.append(
                        AlignedToken(
                            prev_token,
                            start=token_start_time,
                            duration=token_duration,
                            text=tokenizer.decode([prev_token], self.vocabulary),
                        )
                    )

                token_boundaries.append((t, None))
                prev_token = token_idx

            if prev_token != -1 and not tokenizer.is_special_token(
                prev_token, self.vocabulary
            ):
                last_non_blank = token_boundaries[-1][0]
                for t in range(features_len - 1, token_boundaries[-1][0], -1):
                    if int(best_tokens[t]) != len(self.vocabulary):
                        last_non_blank = t
                        break

                token_start_time = (
                    token_boundaries[-1][0]
                    * self.encoder_config.subsampling_factor
                    / self.preprocessor_config.sample_rate
                    * self.preprocessor_config.hop_length
                )

                token_end_time = (
                    (last_non_blank + 1)
                    * self.encoder_config.subsampling_factor
                    / self.preprocessor_config.sample_rate
                    * self.preprocessor_config.hop_length
                )

                token_duration = token_end_time - token_start_time

                hypothesis.append(
                    AlignedToken(
                        prev_token,
                        start=token_start_time,
                        duration=token_duration,
                        text=tokenizer.decode([prev_token], self.vocabulary),
                    )
                )

            result = sentences_to_result(tokens_to_sentences(hypothesis))
            results.append(result)

        return results


class ParakeetTDTCTC(ParakeetTDT):
    """Has ConvASRDecoder decoder in `.ctc_decoder` but `.generate` uses TDT decoder all the times (Please open an issue if you need CTC decoder use-case!)"""

    def __init__(self, args: ParakeetTDTCTCArgs):
        # Skip init if already initialized via from_config
        if hasattr(self, "preprocessor_config"):
            return
        super().__init__(args)

        self.ctc_decoder = ConvASRDecoder(args.aux_ctc.decoder)
