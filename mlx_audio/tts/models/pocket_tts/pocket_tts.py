from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Optional, Union

import mlx.core as mx
import mlx.nn as nn

from mlx_audio.codec.models.mimi.modules.conv import ConvTranspose1d
from mlx_audio.tts.models.base import BatchGenerationResult, GenerationResult
from mlx_audio.utils import load_audio, load_weights

from .conditioners import (
    CategoricalConditioner,
    ContinuousConditioner,
    TokenizedText,
    VoiceNameConditioner,
)
from .config import ModelConfig
from .flow_lm import FlowLMModel
from .mimi import MimiAdapter
from .utils import PREDEFINED_VOICES, download_if_necessary, load_predefined_voice
from .weights import map_weights

DEFAULT_AUDIO_PROMPT = "alba"
_BLOCK_FRAMES = 28
_MAX_PREFIX_FRAMES = 1024
_MAX_PROMPT_TOKENS = 256
_MAX_GENERATION_FRAMES = 1024


@dataclass(frozen=True)
class _SamplingParams:
    temperature: float
    lsd_decode_steps: int
    noise_clamp: float | None
    eos_threshold: float

    def __post_init__(self):
        if not isinstance(self.lsd_decode_steps, int) or self.lsd_decode_steps <= 0:
            raise ValueError("lsd_decode_steps must be a positive integer.")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and >= 0.")
        if self.noise_clamp is not None and (
            not math.isfinite(self.noise_clamp) or self.noise_clamp < 0
        ):
            raise ValueError("noise_clamp must be finite and >= 0.")


class _AudioChunkBuffer:
    """Collect whole frames and always allow a final, possibly empty, chunk."""

    def __init__(self, sample_rate: int, interval: float | None = None):
        self.target = None if interval is None else max(1, int(sample_rate * interval))
        self.frames = []
        self.samples = 0

    def push(self, frame: mx.array) -> mx.array | None:
        if not isinstance(frame, mx.array):
            frame = mx.array(frame)
        self.frames.append(frame)
        self.samples += frame.size
        if self.target is not None and self.samples >= self.target:
            return self.flush()
        return None

    def flush(self) -> mx.array:
        frames, self.frames = self.frames, []
        self.samples = 0
        if not frames:
            return mx.zeros((0,), dtype=mx.float32)
        return mx.concatenate(frames) if len(frames) > 1 else frames[0]


class _AudioPrompt(NamedTuple):
    """Voice conditioning before any transformer work or random draws."""

    conditioning: mx.array
    default_key: tuple | None = None

    @property
    def supported(self):
        return self.conditioning.shape[1] <= _MAX_PREFIX_FRAMES


class _Speaker(NamedTuple):
    embedding: mx.array | None
    prefix: tuple = ()
    default_key: tuple | None = None

    @property
    def supported(self):
        return not self.prefix or self.prefix[0][0].shape[2] <= _MAX_PREFIX_FRAMES


@dataclass(slots=True)
class _Request:
    text: str
    voice: str | None
    ref_audio: str | mx.array | None
    sampling: _SamplingParams
    # Reuse a voice already read while checking the batch limits.
    source: _AudioPrompt | _Speaker | None = None


class _Sentence(NamedTuple):
    prompt: mx.array
    limit: int
    tail: int

    @property
    def supported(self):
        return (
            0 < self.prompt.shape[1] <= _MAX_PROMPT_TOKENS
            and 0 < self.limit <= _MAX_GENERATION_FRAMES
            and isinstance(self.tail, int)
            and 0 <= self.tail <= _MAX_GENERATION_FRAMES
        )


@lru_cache(maxsize=32)
def _voice_paths(model_path):
    # Reuse only the paths. Files can be added or replaced between requests.
    root = Path(model_path)
    return (root / "voices", root / "embeddings"), root / "default-voice.safetensors"


class Model(nn.Module):
    def __init__(self, config: ModelConfig | dict[str, Any]):
        super().__init__()
        if isinstance(config, dict):
            config = ModelConfig.from_dict(config)
        self.config = config
        if config.flow_lm is None or config.mimi is None:
            raise ValueError("PocketTTS requires flow_lm and mimi config sections.")

        self.flow_lm = FlowLMModel.from_config(
            config.flow_lm,
            latent_dim=config.flow_lm.ldim or config.mimi.quantizer.dimension,
        )
        self.mimi = MimiAdapter.from_config(config.mimi)
        for conditioner in config.conditioners:
            if conditioner["name"] == "num_speakers" and conditioner["type"] == "lut":
                lut = conditioner["lut"]
                self.flow_lm.num_speakers = CategoricalConditioner(
                    lut["n_bins"], lut["dim"], self.flow_lm.dim
                )
            elif conditioner["name"] == "voice_name" and conditioner["type"] == "lut":
                self.flow_lm.voice_name = VoiceNameConditioner(
                    conditioner["lut"], self.flow_lm.dim
                )
            elif (
                conditioner["name"] == "duration_delta"
                and conditioner["type"] == "continuous"
            ):
                self.flow_lm.duration_delta = ContinuousConditioner(
                    output_dim=self.flow_lm.dim,
                    **conditioner["continuous"],
                )
            else:
                raise ValueError(f"Unsupported conditioner: {conditioner['name']}")

        self.temp = config.temp
        self.lsd_decode_steps = config.lsd_decode_steps
        self.noise_clamp = config.noise_clamp
        self.eos_threshold = config.eos_threshold
        self._sampling_params()
        self._compiled_block = None
        self._phonon_warmup = None
        self._needs_weight_refresh = True

        if (
            config.fuser.get("cross")
            or config.fuser.get("streaming_sum")
            or set(config.fuser.get("sum", []))
            - {"num_speakers", "duration_delta", "voice_name"}
        ):
            raise ValueError("Unsupported Pocket TTS conditioning fuser.")

        self.speaker_proj_weight = None
        if self.flow_lm.voice_name is None:
            self.speaker_proj_weight = mx.zeros(
                (self.flow_lm.dim, config.mimi.seanet.dimension), dtype=mx.float32
            )

    @property
    def sample_rate(self) -> int | None:
        if self.config.mimi is None:
            return None
        return self.config.mimi.sample_rate

    @property
    def model_type(self) -> str:
        return self.config.model_type

    def sanitize(self, weights):
        # Training counter and conditioner padding are unused during inference.
        weights.pop("flow_lm.emb_stats_steps", None)
        for key in list(weights):
            if key.endswith(".learnt_padding"):
                weights.pop(key)
        # Voice sidecars are loaded separately from the model parameters.
        for key in ("speaker_wavs", "emb", "audio_prompt"):
            weights.pop(key, None)
        weights = map_weights(self, weights)
        # Native inference packages can omit the audio encoder. Quantization is
        # handled by the standard loader using the exported config.
        if not any(key.startswith("mimi.encoder.") for key in weights):
            self.config.mimi.encoder_enabled = False
            self.mimi.encoder = self.mimi.encoder_transformer = self.mimi.downsample = (
                None
            )
            self.mimi.encoder_cache = []
        return weights

    def _sampling_params(
        self,
        temperature=None,
        *,
        lsd_decode_steps=None,
        noise_clamp=None,
        eos_threshold=None,
        **_,
    ) -> _SamplingParams:
        # Keep overrides local even when generators are interleaved or closed early.
        return _SamplingParams(
            self.temp if temperature is None else temperature,
            self.lsd_decode_steps if lsd_decode_steps is None else lsd_decode_steps,
            self.noise_clamp if noise_clamp is None else noise_clamp,
            self.eos_threshold if eos_threshold is None else eos_threshold,
        )

    def _can_accelerate(self, sampling: _SamplingParams | None = None):
        sampling = sampling or self._sampling_params()
        return (
            (
                self.flow_lm.voice_name is not None
                or self.flow_lm.flow_type == "drifting"
            )
            and sampling.lsd_decode_steps == 1
            and sampling.noise_clamp is None
            and mx.metal.is_available()
            and mx.default_device() == mx.gpu
        )

    @staticmethod
    def post_load_hook(model: Model, model_path: Path, *, lazy: bool = False) -> Model:
        if not lazy and model._can_accelerate():
            model._ensure_phonon_warmup(eager=True)
        return model

    def _ensure_phonon_warmup(self, *, eager: bool = False):
        if self._phonon_warmup is None:
            from .phonon import Warmup

            self._refresh_generation_weights()
            self._phonon_warmup = Warmup(self, _BLOCK_FRAMES, eager=eager)
        return self._phonon_warmup

    def _invalidate_generation_cache(self):
        self._compiled_block = None
        self._needs_weight_refresh = True
        self.flow_lm._conditioning_embedding = None
        # A running worker owns its old weights. Discard its result on any update.
        if self._phonon_warmup is not None:
            self._phonon_warmup.cancel()
            self._phonon_warmup = None

    def update(self, parameters, strict: bool = True):
        # Conversion also calls update() to donate weights. Only materialize
        # derived values when loading a checkpoint or starting inference.
        self._invalidate_generation_cache()
        return super().update(parameters, strict=strict)

    def update_modules(self, modules, strict: bool = True):
        # nn.quantize replaces modules without going through load_weights().
        self._invalidate_generation_cache()
        return super().update_modules(modules, strict=strict)

    def load_weights(self, weights, strict: bool = True):
        self._invalidate_generation_cache()
        super().load_weights(weights, strict=strict)
        self._refresh_generation_weights()
        return self

    def _refresh_generation_weights(self):
        if not self._needs_weight_refresh:
            return

        def _filter_fn(module, name, _):
            if isinstance(module, ConvTranspose1d) and name == "weight":
                module.update_in_place()
            return True

        self.filter_and_map(_filter_fn)
        self.flow_lm.cache_conditioning()
        self._needs_weight_refresh = False

    def load_from_config(self, strict: bool = True):
        from dataclasses import asdict

        from mlx_audio.utils import apply_quantization

        if self.config.model_path:
            weights = load_weights(Path(self.config.model_path))
        elif self.config.weights_path:
            weights = mx.load(download_if_necessary(self.config.weights_path))
        else:
            weights = {}
            for cfg in (self.config.flow_lm, self.config.mimi):
                if cfg and cfg.weights_path:
                    weights.update(mx.load(download_if_necessary(cfg.weights_path)))
            if not weights:
                raise ValueError("No weights_path configured for PocketTTS.")
        weights = self.sanitize(weights)
        apply_quantization(self, asdict(self.config), weights)
        return self.load_weights(list(weights.items()), strict=strict)

    def init_state(self, voice: str | None = None) -> dict[str, Any]:
        state = {"flow_cache": self.flow_lm.make_cache()}
        if self.flow_lm.voice_name is not None:
            # Keep the choice local to this utterance, including all its chunks.
            state["voice_embedding"] = self.flow_lm.voice_name.for_voice(voice)
        return state

    def _prefill_flow_cache(self, model_state, conditioning: mx.array) -> None:
        self.flow_lm.transformer(
            conditioning.astype(mx.float32), model_state["flow_cache"]
        )
        # Preserve the single-step sampler's random sequence without sampling a latent.
        mx.random.normal((1, self.flow_lm.ldim))

    def _encode_audio(self, audio: mx.array) -> mx.array:
        encoded = self.mimi.encode_to_latent(audio)
        latents = encoded.transpose(0, 2, 1).astype(mx.float32)
        conditioning = latents @ self.speaker_proj_weight.T
        return conditioning

    def get_state_for_audio_prompt(self, audio_conditioning: mx.array | Path | str):
        source = self._load_speaker(audio_conditioning, pipeline=None)
        return self._request_state(source, pipeline=None)

    def _load_audio_prompt(self, audio_conditioning):
        if (
            isinstance(audio_conditioning, str)
            and audio_conditioning in PREDEFINED_VOICES
        ):
            prompt = load_predefined_voice(audio_conditioning)
        elif isinstance(audio_conditioning, (str, Path)) and str(
            audio_conditioning
        ).split("@")[0].endswith(".safetensors"):
            weights = mx.load(download_if_necessary(str(audio_conditioning)))
            if "speaker_wavs" in weights:
                latents = weights["speaker_wavs"]
                if latents.ndim == 2:
                    latents = latents[None]
                prompt = (
                    latents.transpose(0, 2, 1).astype(mx.float32)
                    @ self.speaker_proj_weight.T
                )
            else:
                key = "emb" if "emb" in weights else "audio_prompt"
                prompt = weights[key]
        else:
            audio = self._load_audio(audio_conditioning)
            min_samples = int(self.config.audio_prompt_min_duration * self.sample_rate)
            if audio.shape[-1] < min_samples:
                raise ValueError(
                    f"Audio prompt must be at least {self.config.audio_prompt_min_duration} seconds."
                )
            if self.config.audio_prompt_max_duration is not None:
                audio = audio[
                    ...,
                    : int(self.config.audio_prompt_max_duration * self.sample_rate),
                ]
            if audio.shape[-1] == 0:
                prompt = mx.zeros((1, 0, self.flow_lm.dim))
            else:
                prompt = self._encode_audio(audio)
        if prompt.ndim == 2:
            prompt = prompt[None]
        if (
            prompt.ndim != 3
            or prompt.shape[0] != 1
            or prompt.shape[-1] != self.flow_lm.dim
        ):
            raise ValueError(
                f"Voice embedding must have shape [1, T, {self.flow_lm.dim}], got {prompt.shape}."
            )
        return prompt

    def generate_audio(
        self,
        model_state: dict[str, Any] | None,
        text_to_generate: str,
        frames_after_eos: int | None = None,
    ) -> mx.array:
        buffer = _AudioChunkBuffer(self.sample_rate)
        for chunk in self.generate_audio_stream(
            model_state=model_state,
            text_to_generate=text_to_generate,
            frames_after_eos=frames_after_eos,
        ):
            buffer.push(chunk)
        return buffer.flush()

    def generate_audio_stream(
        self,
        model_state: dict[str, Any] | None,
        text_to_generate: str,
        frames_after_eos: int | None = None,
    ) -> Iterable[mx.array]:
        if model_state is None:
            model_state = self.get_state_for_audio_prompt(
                self._resolve_audio_prompt(None, None, False)
            )
        prompt_num_frames = self._get_flow_cache_num_frames(model_state)
        for sentence in self._sentences(text_to_generate, frames_after_eos):
            self._slice_flow_cache(model_state, prompt_num_frames)
            yield from self._decode_sentence(model_state, sentence)

    def _sentences(self, text: str, tail: int | None) -> Iterable[_Sentence]:
        tokenizer = self.flow_lm.conditioner.tokenizer
        for chunk in split_into_best_sentences(tokenizer, text):
            yield self._prepare_sentence(chunk, tail)

    def _prepare_sentence(self, chunk: str, tail: int | None) -> _Sentence:
        # Each sentence needs its own tail estimate and frame budget.
        if tail is None:
            _, guess = prepare_text_prompt(chunk)
            tail = guess + 2
        limit = int((len(chunk.split()) + 2) * self.mimi.frame_rate)
        prepared = self._prepare_text_tokens(chunk)
        return _Sentence(prepared.tokens, limit, tail)

    def _prepare_text_tokens(self, text: str) -> TokenizedText:
        conditioner = self.flow_lm.conditioner
        prepared = conditioner.prepare(text)
        # With a built-in voice and no audio prefix, very short text can
        # lose its initial consonants. Supply extra context only to the
        # tokenizer, leaving the original chunk and its frame budget intact.
        if self.flow_lm.voice_name is None or prepared.tokens.shape[1] >= 4:
            return prepared
        if not text or text[-1] not in ".!?" or not text.isascii():
            return prepared
        words = text[:-1].split(" ")
        if len(words) > 2 or any(
            not word.isalpha() or (len(word) > 1 and word.isupper()) for word in words
        ):
            return prepared

        # Quoting a lone word splits it into smaller pieces. In a pair,
        # retain the first word's space marker so both words stay intact.
        if len(words) == 1:
            return conditioner.prepare(f'"{words[0]}"{text[-1]}')
        return conditioner.prepare(f'" {words[0]}" {words[1]}{text[-1]}')

    def _decode_sentence(
        self, model_state: dict[str, Any], sentence: _Sentence
    ) -> Iterable[mx.array]:
        sampling = model_state.get("_sampling") or self._sampling_params()
        tokens, max_gen_len, frames_after_eos = sentence
        pipeline = model_state.get("_pipeline")
        if pipeline is not None and sentence.supported:
            yield from pipeline.generate(
                self,
                model_state.get("voice_embedding"),
                TokenizedText(tokens),
                max_gen_len,
                frames_after_eos,
                sampling,
                model_state.get("_speaker_prefix", ()),
            )
            return

        self._refresh_generation_weights()
        decoder = self.mimi.decoder_stream()
        self._prefill_flow_cache(
            model_state, self.flow_lm.conditioner(TokenizedText(tokens))
        )

        # The first frame always runs alone. Reuse its compiled graph if
        # the remaining budget cannot fill even one full block.
        block_frames = _BLOCK_FRAMES if max_gen_len > _BLOCK_FRAMES else 1

        # Pad the prompt cache to a reusable shape. Even the final group
        # needs valid storage for all writes, including unused predictions.
        caches = model_state["flow_cache"]
        offset = caches[0].offset
        groups = math.ceil((max_gen_len - 1) / block_frames)
        required = offset + 1 + groups * block_frames
        capacity = max(256, 1 << (required - 1).bit_length())
        self._expand_flow_cache(model_state, sequence_length=capacity)
        kv = [(c.keys[:, :, :capacity], c.values[:, :, :capacity]) for c in caches]
        prev = mx.full((1, 1, self.flow_lm.ldim), float("nan"))
        block = self._compiled_block
        if block is None:
            # When Metal is still building the fast path, avoid compiling
            # another 28-step graph just to serve the temporary fallback.
            block = self.flow_lm.sample_block
            if not model_state.get("_defer_compile"):
                block = mx.compile(block, inputs=self.flow_lm)
                self._compiled_block = block

        # MLX specializes on Python scalars. Keep only loop counts static and
        # take the square root before rounding to FP32, as in single-step sampling.
        std = mx.array(sampling.temperature**0.5, mx.float32)
        clamp = (
            None
            if sampling.noise_clamp is None
            else mx.array(sampling.noise_clamp, mx.float32)
        )
        threshold = mx.array(sampling.eos_threshold, mx.float32)
        start = 0
        stop = max_gen_len
        while start < max_gen_len:
            # Emit one frame immediately. If the stop falls exactly between
            # groups, only the terminal prediction is still outstanding.
            count = 1 if start == 0 or start == stop else block_frames
            latents, flags, kv = block(
                prev,
                kv,
                mx.array([offset + start], mx.int32),
                model_state.get("voice_embedding"),
                mx.random.state[0],
                sampling.lsd_decode_steps,
                std,
                clamp,
                threshold,
                count,
            )
            prev = latents[:, -1:]
            decoded = latents * self.flow_lm.emb_std + self.flow_lm.emb_mean
            quantized = self.mimi.quantizer(decoded.transpose(0, 2, 1))
            pcm = decoder.decode_step(quantized)[0, 0]
            frames = mx.split(pcm, count)
            mx.eval(flags, frames, kv, prev)
            decisions = flags.tolist()
            if True in decisions:
                first_eos = start + decisions.index(True)
                stop = min(stop, first_eos + max(0, frames_after_eos))

            for cache, (keys, values) in zip(caches, kv):
                cache.keys, cache.values = keys, values
            # The compiled block reads a private copy of the RNG key. Advance
            # the public stream once per consumed prediction, including the
            # unplayed stop frame. Lookahead cannot perturb the next sentence.
            for i, frame in enumerate(frames):
                if start + i == max_gen_len:
                    return
                for cache in caches:
                    cache.offset += 1
                mx.random.normal((1, self.flow_lm.ldim))
                if start + i == stop:
                    return
                yield frame
            start += count

    @property
    def _default_voice(self):
        if self.flow_lm.voice_name is None and self.config.model_path:
            return _voice_paths(self.config.model_path)[1]
        return None

    def _load_speaker(
        self, prompt, pipeline, *, defaults=None
    ) -> _Speaker | _AudioPrompt:
        """Read a prompt without prefilling it until the batch is known to fit."""
        if self.flow_lm.voice_name is not None:
            if pipeline is None or pipeline.voices is None:
                return _Speaker(self.flow_lm.voice_name.for_voice(prompt))
            index = self.flow_lm.voice_name.index_for_voice(prompt)
            return _Speaker(pipeline.voices[index])
        if not isinstance(prompt, Path) or prompt != self._default_voice:
            return _AudioPrompt(self._load_audio_prompt(prompt))

        # Only the checkpoint's own sidecar can be reused between requests.
        if defaults is not None and prompt in defaults:
            return defaults[prompt]
        stat = prompt.stat()
        key = (
            stat.st_dev,
            stat.st_ino,
            stat.st_size,
            stat.st_mtime_ns,
            stat.st_ctime_ns,
        )
        cached = pipeline._speaker if pipeline is not None else None
        if cached is not None and cached.default_key == key:
            source = cached
        else:
            source = _AudioPrompt(self._load_audio_prompt(prompt), key)
        if defaults is not None:
            defaults[prompt] = source
        return source

    def _prepare_speaker(self, source: _Speaker | _AudioPrompt, pipeline) -> _Speaker:
        if isinstance(source, _Speaker):
            return source
        if not source.conditioning.shape[1]:
            return _Speaker(None)
        cacheable = (
            source.default_key is not None and source.supported and pipeline is not None
        )
        if cacheable:
            # Another row may have filled the cache since the length check.
            cached = pipeline._speaker
            if cached is not None and cached.default_key == source.default_key:
                return cached
        caches = self.flow_lm.make_cache()
        self.flow_lm.transformer(source.conditioning.astype(mx.float32), caches)
        speaker = _Speaker(
            None, tuple(cache.state for cache in caches), source.default_key
        )
        if cacheable:
            # Materialize before publishing to callers on other streams.
            mx.eval(speaker.prefix)
            pipeline._speaker = speaker
        return speaker

    def _request_state(self, source, pipeline):
        # A grouped sentence can grow its own cache without mutating the prefix.
        state = {"flow_cache": self.flow_lm.make_cache()}
        if pipeline is None and isinstance(source, _AudioPrompt):
            prompt = source.conditioning
            if prompt.shape[1]:
                self._prefill_flow_cache(state, prompt)
                self._slice_flow_cache(state, prompt.shape[1])
            return state
        speaker = self._prepare_speaker(source, pipeline)
        if speaker.embedding is not None:
            state["voice_embedding"] = speaker.embedding
        if speaker.prefix:
            # Serial generation consumes one draw even for the cached default.
            mx.random.normal((1, self.flow_lm.ldim))
            for cache, pair in zip(state["flow_cache"], speaker.prefix, strict=True):
                cache.state = pair
        if pipeline is not None and speaker.supported:
            state["_pipeline"] = pipeline
            if speaker.prefix:
                state["_speaker_prefix"] = speaker.prefix
        return state

    def generate(
        self,
        text: str,
        voice: Optional[str] = None,
        ref_audio: Optional[Union[str, mx.array]] = None,
        temperature: Optional[float] = None,
        verbose: bool = False,
        stream: bool = False,
        streaming_interval: float = 2.0,
        frames_after_eos: Optional[int] = None,
        **kwargs,
    ) -> Iterable[GenerationResult]:
        sampling = self._sampling_params(temperature, **kwargs)
        yield from self._generate_request(
            _Request(text, voice, ref_audio, sampling),
            stream,
            streaming_interval,
            frames_after_eos,
            verbose,
        )

    def _generate_request(
        self, req: _Request, stream, streaming_interval, frames_after_eos, verbose
    ):
        text, sampling = req.text, req.sampling
        token_count = len(text.split())
        warmup = None
        try:
            # Choose once for all sentences, even if warmup finishes mid-stream.
            eligible = self._can_accelerate(sampling)
            job = self._ensure_phonon_warmup() if eligible else self._phonon_warmup
            pipeline = None
            if job is not None and job.pending:
                warmup = job
                warmup.pause()
            elif eligible:
                pipeline = job.pipeline
            source = req.source
            if source is None:
                prompt = self._resolve_audio_prompt(req.voice, req.ref_audio, verbose)
                source = self._load_speaker(prompt, pipeline)
            model_state = self._request_state(source, pipeline)
            model_state["_sampling"] = sampling
            if warmup is not None:
                model_state["_defer_compile"] = True
            if not stream:
                start_time = time.perf_counter()
                audio = self.generate_audio(
                    model_state=model_state,
                    text_to_generate=text,
                    frames_after_eos=frames_after_eos,
                )
                yield _build_generation_result(
                    audio=audio,
                    sample_rate=self.sample_rate,
                    start_time=start_time,
                    segment_idx=0,
                    token_count=token_count,
                )
                return

            buffer = _AudioChunkBuffer(self.sample_rate, streaming_interval)
            segment_idx = 0
            start_time = time.perf_counter()
            for chunk in self.generate_audio_stream(
                model_state=model_state,
                text_to_generate=text,
                frames_after_eos=frames_after_eos,
            ):
                audio = buffer.push(chunk)
                if audio is None:
                    continue
                yield _build_generation_result(
                    audio=audio,
                    sample_rate=self.sample_rate,
                    start_time=start_time,
                    segment_idx=segment_idx,
                    token_count=token_count,
                    is_streaming_chunk=True,
                )
                segment_idx += 1
                start_time = time.perf_counter()

            yield _build_generation_result(
                audio=buffer.flush(),
                sample_rate=self.sample_rate,
                start_time=start_time,
                segment_idx=segment_idx,
                token_count=token_count,
                is_streaming_chunk=True,
                is_final_chunk=True,
            )
        finally:
            if warmup is not None:
                warmup.resume()

    def validate_tts_request(
        self, *, input: str, voice=None, ref_audio=None, temperature=None, **kwargs
    ) -> None:
        """Reject invalid server requests before they join another user's batch."""
        if not input.strip():
            raise ValueError("Text prompt cannot be empty")
        self._sampling_params(temperature, **kwargs)
        # Leave reference decoding to the server. Built-in voices reject
        # references before attempting any file or network access.
        if self.flow_lm.voice_name is not None:
            prompt = self._resolve_audio_prompt(voice, ref_audio, False)
            self.flow_lm.voice_name.index_for_voice(prompt)
        elif ref_audio is None and voice:
            self._resolve_audio_prompt(voice, None, False)

    def supports_tts_batch(
        self, *, voice=None, ref_audio=None, ref_text=None, stream=False, **kwargs
    ) -> bool:
        if stream or ref_audio is not None or ref_text is not None:
            return False
        # A caller-supplied path or URL can still fail at read time. Only
        # auto-batch built-in voices and files bundled with the checkpoint.
        if voice and self.flow_lm.voice_name is None:
            return isinstance(self._resolve_audio_prompt(voice, None, False), Path)
        return True

    def batch_generate(
        self,
        texts: list[str],
        voices: Optional[list[Optional[str]]] = None,
        ref_audios: Optional[list[Optional[Union[str, mx.array]]]] = None,
        temperature: Optional[Union[float, list[float]]] = None,
        stream: bool = False,
        streaming_interval: float = 2.0,
        frames_after_eos: Optional[int] = None,
        verbose: bool = False,
        **kwargs,
    ) -> Iterable[BatchGenerationResult]:
        """Synthesize independent prompts and identify each result by sequence_idx."""
        from .batch import generate

        yield from generate(
            self,
            texts,
            voices,
            ref_audios,
            temperature,
            stream,
            streaming_interval,
            frames_after_eos,
            verbose,
            kwargs,
        )

    def _load_audio(self, audio_conditioning: mx.array | Path | str) -> mx.array:
        if isinstance(audio_conditioning, (str, Path)):
            audio_path = download_if_necessary(str(audio_conditioning))
            audio = load_audio(str(audio_path), sample_rate=self.sample_rate)
        else:
            audio = audio_conditioning
        if not isinstance(audio, mx.array):
            audio = mx.array(audio)
        if audio.ndim == 1:
            audio = audio[None, None, :]
        elif audio.ndim == 2:
            if audio.shape[0] > 1:
                audio = mx.mean(audio, axis=0, keepdims=True)
            audio = audio[None, :, :]
        return audio.astype(mx.float32)

    def _slice_flow_cache(self, model_state: dict[str, Any], num_frames: int) -> None:
        caches = model_state.get("flow_cache", [])
        for cache in caches:
            if cache.keys is None:
                continue
            if (
                cache.keys.shape[2]
                == cache.values.shape[2]
                == cache.offset
                == num_frames
            ):
                continue
            cache.keys = cache.keys[..., :num_frames, :]
            cache.values = cache.values[..., :num_frames, :]
            cache.offset = min(cache.offset, num_frames)

    def _get_flow_cache_num_frames(self, model_state: dict[str, Any]) -> int:
        caches = model_state.get("flow_cache", [])
        for cache in caches:
            if cache.keys is None:
                continue
            return min(cache.offset, cache.keys.shape[2])
        return 0

    def _expand_flow_cache(
        self, model_state: dict[str, Any], sequence_length: int
    ) -> None:
        caches = model_state.get("flow_cache", [])
        for cache in caches:
            if cache.keys is None:
                continue
            current_length = cache.keys.shape[2]
            if current_length >= sequence_length:
                continue
            pad = sequence_length - current_length
            zeros_k = mx.zeros(
                (
                    cache.keys.shape[0],
                    cache.keys.shape[1],
                    pad,
                    cache.keys.shape[3],
                ),
                cache.keys.dtype,
            )
            zeros_v = mx.zeros(
                (
                    cache.values.shape[0],
                    cache.values.shape[1],
                    pad,
                    cache.values.shape[3],
                ),
                cache.values.dtype,
            )
            cache.keys = mx.concatenate([cache.keys, zeros_k], axis=2)
            cache.values = mx.concatenate([cache.values, zeros_v], axis=2)

    def _resolve_audio_prompt(
        self,
        voice: str | None,
        ref_audio: str | mx.array | None,
        verbose: bool,
    ):
        if self.flow_lm.voice_name is not None:
            if ref_audio is not None:
                raise ValueError(
                    "This model only supports built-in voices. Omit ref_audio."
                )
            return voice or "default"
        if ref_audio is not None:
            return load_audio(ref_audio, sample_rate=self.sample_rate)

        if self.config.model_path:
            directories, default_voice = _voice_paths(self.config.model_path)
            voices = {
                p.stem.lower(): p
                for directory in directories
                if directory.is_dir()
                for p in sorted(directory.glob("*.safetensors"))
            }
            if default_voice.is_file():
                voices.setdefault("default", default_voice)
            if voice is None and voices:
                return voices.get(
                    "default",
                    voices.get(DEFAULT_AUDIO_PROMPT, next(iter(voices.values()))),
                )
            if voice and voice.lower() in voices:
                return voices[voice.lower()]
            if (
                voices
                and self.mimi.encoder is None
                and voice
                and not (
                    voice.startswith(("http://", "https://", "hf://"))
                    or os.path.exists(voice)
                )
            ):
                raise ValueError(
                    f"Unknown voice '{voice}'. Available voices: {', '.join(voices)}"
                )

        prompt = voice or DEFAULT_AUDIO_PROMPT
        if isinstance(prompt, str):
            if prompt in PREDEFINED_VOICES:
                return prompt
            normalized = prompt.lower()
            if normalized in PREDEFINED_VOICES:
                return normalized
            if prompt.startswith(("http://", "https://", "hf://")):
                return prompt
            if os.path.exists(prompt):
                return prompt
            if verbose:
                print(
                    f"Voice '{prompt}' not found for pocket_tts; using '{DEFAULT_AUDIO_PROMPT}' instead."
                )
            return DEFAULT_AUDIO_PROMPT

        return prompt


def _format_duration(duration_seconds: float) -> str:
    duration_mins = int(duration_seconds // 60)
    duration_secs = int(duration_seconds % 60)
    duration_ms = int((duration_seconds % 1) * 1000)
    duration_hours = int(duration_seconds // 3600)
    return f"{duration_hours:02d}:{duration_mins:02d}:{duration_secs:02d}.{duration_ms:03d}"


def _build_generation_result(
    audio: mx.array,
    sample_rate: int,
    start_time: float,
    segment_idx: int,
    token_count: int,
    is_streaming_chunk: bool = False,
    is_final_chunk: bool = False,
) -> GenerationResult:
    samples = int(audio.shape[0])
    audio_duration_seconds = samples / sample_rate if sample_rate else 0.0
    elapsed_time = time.perf_counter() - start_time
    real_time_factor = (
        audio_duration_seconds / elapsed_time if elapsed_time > 0 else 0.0
    )

    return GenerationResult(
        audio=audio,
        samples=samples,
        sample_rate=sample_rate,
        segment_idx=segment_idx,
        token_count=token_count,
        audio_duration=_format_duration(audio_duration_seconds),
        real_time_factor=real_time_factor,
        prompt={
            "tokens": token_count,
            "tokens-per-sec": (
                round(token_count / elapsed_time, 2) if elapsed_time > 0 else 0.0
            ),
        },
        audio_samples={
            "samples": samples,
            "samples-per-sec": (
                round(samples / elapsed_time, 2) if elapsed_time > 0 else 0.0
            ),
        },
        processing_time_seconds=elapsed_time,
        peak_memory_usage=mx.get_peak_memory() / 1e9,
        is_streaming_chunk=is_streaming_chunk,
        is_final_chunk=is_final_chunk,
    )


_TERMINAL_PUNCTUATION = ".!?\u2026"
_WEAK_PUNCTUATION = ",;:-\u2013\u2014"
_CLOSERS = "\"'\u201d\u2019)]\u00bb"


def _ensure_terminal_punctuation(text: str) -> str:
    """Make sure the prompt ends with sentence-final punctuation.

    The model is trained on sentences that end with a period, a question mark
    or an exclamation mark. Without one, the last word is often mispronounced
    or repeated. Text that already ends with one, possibly followed by closing
    quotes or brackets, is left alone. A trailing comma, colon or dash is
    replaced by a period. Anything else gets a period after the closing quote
    or bracket.
    """
    core = text.rstrip(_CLOSERS + " ")
    closers = text[len(core) :].strip()
    if not core or core[-1] in _TERMINAL_PUNCTUATION:
        return text
    if core[-1] in _WEAK_PUNCTUATION:
        return core.rstrip(_WEAK_PUNCTUATION + " ") + "." + closers
    return text + "."


def prepare_text_prompt(text: str) -> tuple[str, int]:
    text = text.strip()
    if text == "":
        raise ValueError("Text prompt cannot be empty")
    text = text.replace("\n", " ").replace("\r", " ").replace("  ", " ")
    # Curly apostrophes never appear in the model's training data, so
    # "wouldn\u2019t" is misread. Use plain ones, as pocket-tts does.
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    number_of_words = len(text.split())
    if number_of_words <= 4:
        frames_after_eos_guess = 3
    else:
        frames_after_eos_guess = 1

    if not text[0].isupper():
        text = text[0].upper() + text[1:]

    text = _ensure_terminal_punctuation(text)

    if len(text.split()) < 5:
        text = " " * 8 + text

    return text, frames_after_eos_guess


# Abbreviations that always precede a name or an example, never end a sentence.
_TITLES = {"Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Rev.", "vs.", "e.g.", "i.e."}


def _is_inner_punctuation(
    list_of_tokens: list[int], segment_start_idx: int, tokenizer
) -> bool:
    """Return True when the punctuation right before segment_start_idx does not
    end a sentence: it is followed by a letter or digit without a space ("3.14",
    "4 p.m.", "www.kyutai.org", "jo@icloud.com"), or it ends a title that
    precedes a name ("Dr. Miller", "e.g. this"), as in pocket-tts.

    Only the tokens next to the boundary are decoded. Decoding the period
    together with the next token keeps the space between them: in "I counted
    to 3. 14 people were there." the period ends a sentence.
    """
    after = tokenizer.decode(
        list_of_tokens[segment_start_idx - 1 : segment_start_idx + 1]
    )
    if len(after) >= 2 and after[1].isalnum():
        return True
    window_start = max(0, segment_start_idx - 6)
    words = tokenizer.decode(list_of_tokens[window_start:segment_start_idx]).split()
    # The first word of the window may be cut, unless the window starts the text.
    return (
        bool(words) and words[-1] in _TITLES and (len(words) > 1 or window_start == 0)
    )


# A closing quote can span several byte tokens; bound the lookahead so the
# check stays linear.
_MAX_CLOSER_TOKENS = 8
# Characters allowed after the punctuation while skipping closers: U+FFFD is an
# incomplete closer.
_CLOSERS_OR_PARTIAL = _CLOSERS + "\ufffd"


def _skip_closers(list_of_tokens: list[int], segment_start_idx: int, tokenizer) -> int:
    """Return where the sentence starting at segment_start_idx should really
    start: after the closing quotes and brackets that directly follow the
    punctuation, as in "“Stop.”" or "(quietly.)", so that they stay with
    their sentence instead of starting the next one, as in pocket-tts.

    A closer like the curly quote is made of byte tokens that decode to U+FFFD
    on their own, so the tokens are decoded together with the punctuation and
    the start only moves past complete closers. A closer preceded by a space
    opens the next sentence and is left alone.
    """
    punctuation = tokenizer.decode(
        list_of_tokens[segment_start_idx - 1 : segment_start_idx]
    )
    start = segment_start_idx
    stop = min(len(list_of_tokens), segment_start_idx + _MAX_CLOSER_TOKENS)
    for end in range(segment_start_idx + 1, stop + 1):
        window = tokenizer.decode(list_of_tokens[segment_start_idx - 1 : end])
        after = window[len(punctuation) :]
        if not after or any(c not in _CLOSERS_OR_PARTIAL for c in after):
            break
        if "\ufffd" not in after:
            start = end
    return start


def split_into_best_sentences(tokenizer, text_to_generate: str) -> list[str]:
    text_to_generate, _ = prepare_text_prompt(text_to_generate)
    text_to_generate = text_to_generate.strip()

    # Split on the host. Custom tokenizers may only expose TokenizedText.
    def ids(text):
        if hasattr(tokenizer, "encode_ids"):
            return tokenizer.encode_ids(text)
        return tokenizer(text).tokens.tolist()[0]

    list_of_tokens = ids(text_to_generate)
    _, *end_of_sentence_tokens = ids(".!...?")

    end_of_sentences_indices = [0]
    previous_was_end_of_sentence_token = False

    for token_idx, token in enumerate(list_of_tokens):
        if token in end_of_sentence_tokens:
            previous_was_end_of_sentence_token = True
        else:
            if previous_was_end_of_sentence_token and not _is_inner_punctuation(
                list_of_tokens, token_idx, tokenizer
            ):
                start = _skip_closers(list_of_tokens, token_idx, tokenizer)
                if start < len(list_of_tokens):
                    end_of_sentences_indices.append(start)
            previous_was_end_of_sentence_token = False
    end_of_sentences_indices.append(len(list_of_tokens))

    nb_tokens_and_sentences = []
    for i in range(len(end_of_sentences_indices) - 1):
        start = end_of_sentences_indices[i]
        end = end_of_sentences_indices[i + 1]
        text = tokenizer.decode(list_of_tokens[start:end])
        nb_tokens_and_sentences.append((end - start, text))

    max_nb_tokens_in_a_chunk = 50
    chunks = []
    current_chunk = ""
    current_nb_of_tokens_in_chunk = 0
    for nb_tokens, sentence in nb_tokens_and_sentences:
        if current_chunk == "":
            current_chunk = sentence
            current_nb_of_tokens_in_chunk = nb_tokens
            continue

        if current_nb_of_tokens_in_chunk + nb_tokens > max_nb_tokens_in_a_chunk:
            chunks.append(current_chunk.strip())
            current_chunk = sentence
            current_nb_of_tokens_in_chunk = nb_tokens
        else:
            current_chunk += " " + sentence
            current_nb_of_tokens_in_chunk += nb_tokens

    if current_chunk != "":
        chunks.append(current_chunk.strip())

    return chunks
