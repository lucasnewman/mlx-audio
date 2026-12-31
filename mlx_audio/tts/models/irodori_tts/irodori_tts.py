from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Generator, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio.codec.models.dacvae import DACVAE
from mlx_audio.tts.models.base import GenerationResult
from mlx_audio.utils import load_audio as load_audio_any

from .config import ModelConfig
from .duration import build_duration_features
from .model import IrodoriDiT
from .sampling import sample_euler_cfg, sample_euler_meanflow
from .sampling_v5 import CfgGuidanceV5, sample_euler_meanflow_v5, sample_euler_rf_cfg_v5
from .text import (
    encode_text,
    encode_text_exact,
    normalize_text,
    normalize_text_v5,
    tag_dropout_text,
)
from .v5 import IrodoriDiTV5

# audiotools measures a clip shorter than this zero-padded up to it, so a short
# reference is normalized the same way here as it is upstream.
_V5_LOUDNESS_MIN_SECONDS = 0.5


def _find_silence_point(
    latent: mx.array,
    window_size: int = 20,
    std_threshold: float = 0.05,
    mean_threshold: float = 0.1,
) -> int:
    """Detect trailing silence in generated latent (same heuristic as Echo TTS).

    The model fills the frames after the end of the speech with near-zero
    values; this is the start of the first flat window (the sequence is treated
    as followed by zeros), or the number of frames if there is none.
    """
    # latent: (T, D)
    padded = mx.concatenate(
        [latent, mx.zeros((window_size, latent.shape[-1]), dtype=latent.dtype)], axis=0
    )
    for i in range(int(padded.shape[0] - window_size)):
        window = padded[i : i + window_size]
        if (
            float(window.std()) < std_threshold
            and abs(float(window.mean())) < mean_threshold
        ):
            return i
    return int(latent.shape[0])


def _check_v5_options(options: dict, kwargs: dict) -> None:
    """Reject sampling options that are out of range.

    Upstream validates a request before it touches the model
    (``irodori_tts/request.py``); without the same checks a bad value fails
    somewhere far less obvious, or silently does nothing.
    """

    def _finite(name: str, value) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite, got {value!r}")
        return number

    for name in ("duration_scale", "min_seconds"):
        if _finite(name, options[name]) <= 0:
            raise ValueError(f"{name} must be > 0, got {options[name]!r}")
    if int(options["num_steps"]) <= 0:
        raise ValueError(f"num_steps must be > 0, got {options['num_steps']!r}")
    for name in (
        "cfg_scale_text",
        "cfg_scale_speaker",
        "cfg_scale_voice",
        "cfg_scale_style",
        "cfg_scale_tag",
    ):
        if _finite(name, options[name]) < 0:
            raise ValueError(f"{name} must be nonnegative, got {options[name]!r}")
    for name in (
        "cfg_min_t",
        "cfg_max_t",
        "cfg_min_t_voice",
        "cfg_min_t_style",
        "cfg_min_t_tag",
    ):
        _finite(name, options[name])
    for name in (
        "max_seconds",
        "truncation_factor",
        "rescale_k",
        "rescale_sigma",
        "speaker_kv_scale",
    ):
        value = options[name]
        if value is not None and _finite(name, value) <= 0:
            raise ValueError(f"{name} must be > 0 when set, got {value!r}")
    if (options["rescale_k"] is None) != (options["rescale_sigma"] is None):
        raise ValueError("rescale_k and rescale_sigma must be set together.")
    min_t = options["speaker_kv_min_t"]
    if min_t is not None and not 0.0 <= _finite("speaker_kv_min_t", min_t) <= 1.0:
        raise ValueError(f"speaker_kv_min_t must be in [0, 1], got {min_t!r}")
    layers = options["speaker_kv_max_layers"]
    if layers is not None and int(layers) < 0:
        raise ValueError(f"speaker_kv_max_layers must be >= 0 when set, got {layers!r}")
    if int(options["tail_window_size"]) < 1:
        raise ValueError(
            f"tail_window_size must be >= 1, got {options['tail_window_size']!r}"
        )

    seconds = kwargs.get("seconds")
    if seconds is not None and _finite("seconds", seconds) <= 0:
        raise ValueError(f"seconds must be > 0 when provided, got {seconds!r}")
    max_ref = kwargs.get("max_ref_seconds")
    if max_ref is not None:
        # A value <= 0 is meaningful: it disables the reference cap.
        _finite("max_ref_seconds", max_ref)


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model = (
            IrodoriDiTV5(config.dit) if config.is_v5 else IrodoriDiT(config.dit)
        )
        self.dacvae: DACVAE | None = None
        self._tokenizer = None
        self._caption_tokenizer = None
        self._model_path: Path | None = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def sample_rate(self) -> int:
        return self.config.sample_rate

    @property
    def model_type(self) -> str:
        return self.config.model_type

    def __call__(self, *args, **kwargs):
        return self.model(*args, **kwargs)

    # ------------------------------------------------------------------
    # Weight loading hooks
    # ------------------------------------------------------------------

    # PyTorch Sequential submodules use integer keys; MLX nn.Sequential nests
    # them under "layers.N" instead.
    _SEQUENTIAL_PREFIXES = ("cond_module.", "delta_cond_module.")

    def sanitize(self, weights: dict) -> dict:
        """
        Remap Irodori PyTorch weight keys to mlx-audio MLX conventions:
          cond_module.0.weight        → cond_module.layers.0.weight
          delta_cond_module.0.weight  → delta_cond_module.layers.0.weight
          <key>                       → model.<key>
        """
        out = {}
        for k, v in weights.items():
            if k.startswith(self._SEQUENTIAL_PREFIXES):
                parts = k.split(".")
                if len(parts) > 1 and parts[1].isdigit():
                    k = ".".join([parts[0], "layers", parts[1], *parts[2:]])
            # Nest under self.model
            out_key = f"model.{k}" if not k.startswith("model.") else k
            out[out_key] = v
        return out

    @classmethod
    def post_load_hook(cls, model: "Model", model_path: Path) -> "Model":
        """Load DACVAE codec after model weights are loaded.

        Looks for a local dacvae/ subdirectory first (produced by convert.py),
        then falls back to downloading model.config.dacvae_repo from HuggingFace.
        """
        import json as _json

        from mlx_audio.codec.models.dacvae import DACVAEConfig

        model._model_path = Path(model_path)

        local_dacvae = Path(model_path) / "dacvae"
        try:
            if local_dacvae.is_dir():
                with open(local_dacvae / "config.json") as f:
                    cfg = DACVAEConfig(**_json.load(f))
                dac = DACVAE(cfg)
                dac.load_weights(str(local_dacvae / "model.safetensors"))
                import mlx.core as _mx

                _mx.eval(dac.parameters())
                model.dacvae = dac
            else:
                model.dacvae = DACVAE.from_pretrained(model.config.dacvae_repo)
        except Exception as e:
            import warnings

            warnings.warn(
                f"Could not load DACVAE: {e}\n"
                "Set model.dacvae manually before calling generate()."
            )
            model.dacvae = None
        return model

    # ------------------------------------------------------------------
    # Tokenisation
    # ------------------------------------------------------------------

    def _load_tokenizer(self, repo: str):
        """Prefer a tokenizer bundled with the converted weights (v4 ships one)
        so inference does not depend on the upstream repo staying available."""
        from transformers import AutoTokenizer

        if self._model_path is not None:
            bundled = self._model_path / "tokenizer"
            if (bundled / "tokenizer_config.json").is_file():
                return AutoTokenizer.from_pretrained(str(bundled))
        return AutoTokenizer.from_pretrained(
            repo, revision=self.config.dit.text_encoder_revision
        )

    def _get_tokenizer(self):
        if self._tokenizer is None:
            tokenizer = self._load_tokenizer(self.config.dit.text_tokenizer_repo)
            if self.config.is_v5:
                self._check_v5_tokenizer(tokenizer)
            self._tokenizer = tokenizer
        return self._tokenizer

    def _check_v5_tokenizer(self, tokenizer) -> None:
        """Refuse a tokenizer without v5's scoped-tag control tokens.

        They are appended after the backbone vocabulary and the matching
        embedding rows sit at those ids, so a tokenizer that lacks them splits
        ``<whisper>`` into ordinary tokens and the scopes silently stop working.
        Every converted checkpoint bundles a tokenizer that has them; this
        catches the fallback to a plain upstream tokenizer.
        """
        expected = self.config.dit.text_vocab_size_resolved
        if len(tokenizer) != expected:
            raise ValueError(
                f"Tokenizer has {len(tokenizer)} tokens but this v5 checkpoint "
                f"expects {expected} (its {len(self.config.dit.text_special_tokens_resolved)} "
                "scoped-tag control tokens are missing). Use the tokenizer "
                "bundled with the converted model."
            )

    def _get_caption_tokenizer(self):
        if self._caption_tokenizer is None:
            repo = self.config.dit.caption_tokenizer_repo_resolved
            # Reuse text tokenizer if repo is the same
            if repo == self.config.dit.text_tokenizer_repo:
                self._caption_tokenizer = self._get_tokenizer()
            else:
                self._caption_tokenizer = self._load_tokenizer(repo)
        return self._caption_tokenizer

    def _prepare_text(
        self, text: str, max_length: Optional[int] = None
    ) -> tuple[mx.array, mx.array]:
        """
        Normalise and tokenise text, returning (input_ids, mask) as MLX arrays.
        Matches Irodori's PretrainedTextTokenizer: BOS prepended manually,
        right-padded to max_length.
        """
        if max_length is None:
            max_length = self.config.max_text_length

        # Upstream tokenizes normalize_text(raw).strip().
        text = normalize_text(text).strip()
        return encode_text(
            text,
            tokenizer=self._get_tokenizer(),
            max_length=max_length,
            add_bos=self.config.dit.text_add_bos,
        )

    def _prepare_caption(
        self, caption: str, max_length: Optional[int] = None
    ) -> tuple[mx.array, mx.array]:
        if max_length is None:
            max_length = self.config.max_caption_length
        return encode_text(
            caption,
            tokenizer=self._get_caption_tokenizer(),
            max_length=max_length,
            add_bos=self.config.dit.caption_add_bos_resolved,
        )

    # ------------------------------------------------------------------
    # Reference audio encoding
    # ------------------------------------------------------------------

    def _load_ref_waveform(self, ref: str | mx.array) -> mx.array:
        """Load a reference clip as mono (1, samples) at the model sample rate."""
        audio = (
            load_audio_any(ref, sample_rate=self.sample_rate)
            if isinstance(ref, str)
            else ref
        )
        if audio.ndim == 1:
            audio = audio[None, :]
        elif audio.ndim == 2 and audio.shape[0] > 1:
            audio = mx.mean(audio, axis=0, keepdims=True)
        return audio

    def _max_ref_latent_steps(self, max_ref_seconds: Optional[float] = None) -> int:
        """Latent-step budget for the reference, from ref_max_seconds and the
        hard max_speaker_latent_length cap."""
        seconds = (
            self.config.ref_max_seconds
            if max_ref_seconds is None
            else float(max_ref_seconds)
        )
        limit = self.config.max_speaker_latent_length
        if seconds > 0:
            steps = int(
                seconds * self.config.sample_rate / self.config.audio_downsample_factor
            )
            limit = min(limit, max(1, steps))
        return limit

    def _encode_ref_audio(
        self,
        audio: mx.array,
        max_ref_seconds: Optional[float] = None,
    ) -> tuple[mx.array, mx.array]:
        """
        Encode a single reference waveform with DACVAE.
        audio: (1, samples) at config.sample_rate
        Returns (latent, mask): latent (1, T, latent_dim), mask (1, T) bool
        """
        assert self.dacvae is not None, "DACVAE not loaded"

        max_steps = self._max_ref_latent_steps(max_ref_seconds)
        audio = audio[:, : max_steps * self.config.audio_downsample_factor]

        # DACVAE encode expects (B, L, 1)
        audio_in = audio[:, :, None]  # (1, L, 1)
        latent = self.dacvae.encode(audio_in)  # (1, latent_dim, T) channels-first
        latent = mx.transpose(latent, (0, 2, 1))  # (1, T, latent_dim) sequence-first

        actual_t = int(audio.shape[1]) // self.config.audio_downsample_factor
        actual_t = min(actual_t, latent.shape[1])
        latent = latent[:, :actual_t]

        return latent, mx.ones((1, actual_t), dtype=mx.bool_)

    def _encode_ref_audios(
        self,
        audios: list[mx.array],
        max_ref_seconds: Optional[float] = None,
    ) -> tuple[mx.array, mx.array]:
        """
        Encode reference clips independently and concatenate them in input order,
        then trim to the reference budget. v4 was trained on multiple shorter
        clips from the same speaker rather than one long recording.
        """
        max_steps = self._max_ref_latent_steps(max_ref_seconds)

        pieces: list[mx.array] = []
        total = 0
        for audio in audios:
            latent, _ = self._encode_ref_audio(audio, max_ref_seconds=max_ref_seconds)
            if latent.shape[1] == 0:
                continue
            pieces.append(latent)
            total += int(latent.shape[1])
            if total >= max_steps:
                break
        if not pieces:
            raise ValueError("Reference audio produced an empty latent.")

        latent = mx.concatenate(pieces, axis=1)[:, :max_steps]
        steps = int(latent.shape[1])

        # Align to speaker_patch_size so no partial patch is dropped silently
        p = self.config.dit.speaker_patch_size
        if p > 1 and steps % p != 0:
            steps = (steps // p) * p
            latent = latent[:, :steps]
        if steps == 0:
            raise ValueError(
                f"Reference audio is too short: at least {p} latent frames "
                f"({p * self.config.audio_downsample_factor / self.config.sample_rate:.2f}s) "
                "are required."
            )

        return latent, mx.ones((1, steps), dtype=mx.bool_)

    # ------------------------------------------------------------------
    # Latent generation (sampling)
    # ------------------------------------------------------------------

    def generate_latents(
        self,
        text: str,
        ref_latent: mx.array | None = None,
        ref_mask: mx.array | None = None,
        caption: str | None = None,
        rng_seed: int | None = None,
        seconds: float | None = None,
        duration_scale: float | None = None,
        min_seconds: float | None = None,
        max_seconds: float | None = None,
        **sampling_kwargs,
    ) -> tuple[mx.array, int]:
        """
        Generate latents from text and optional reference audio.
        Returns (latent, latent_steps) where latent_steps is the number of frames.

        For v5, ref_latent is (1, frames, latent_dim) with an optional boolean
        ref_mask of shape (1, frames). Only waveform inputs require DACVAE.
        """
        if self.config.is_v5:
            instruct = sampling_kwargs.pop("instruct", None)
            sampling_kwargs.update(
                duration_scale=duration_scale,
                min_seconds=min_seconds,
                max_seconds=max_seconds,
            )
            if rng_seed is not None:
                sampling_kwargs["rng_seed"] = rng_seed
            latent, _, _, _ = self._generate_latents_v5(
                text,
                options=self._v5_options(sampling_kwargs),
                ref_latent=ref_latent,
                ref_mask=ref_mask,
                caption=caption or instruct,
                seconds=seconds,
                **sampling_kwargs,
            )
            return latent, latent.shape[1]

        # Preserve the defaults for direct v1-v4.1 calls.
        rng_seed = 0 if rng_seed is None else rng_seed
        duration_scale = 1.0 if duration_scale is None else duration_scale
        min_seconds = 0.5 if min_seconds is None else min_seconds
        max_seconds = 30.0 if max_seconds is None else max_seconds
        text_input_ids, text_mask = self._prepare_text(text)

        caption_input_ids: Optional[mx.array] = None
        caption_mask: Optional[mx.array] = None

        if self.config.dit.use_caption_condition:
            # Upstream strips the caption but does not run normalize_text on it.
            cap = "" if caption is None else str(caption).strip()
            caption_input_ids, caption_mask = self._prepare_caption(cap)
            if not cap:
                # An empty caption still tokenizes to a BOS token. Leaving it
                # unmasked would present it as a real caption to the DiT and to
                # the duration predictor, so mask it out entirely.
                caption_mask = mx.zeros_like(caption_mask)

        if self.config.dit.use_speaker_condition_resolved:
            if ref_latent is None:
                ref_latent = mx.zeros(
                    # At least one full speaker patch, otherwise patching
                    # yields an empty sequence (v4 uses speaker_patch_size=4).
                    (
                        1,
                        self.config.dit.speaker_patch_size,
                        self.config.dit.latent_dim,
                    )
                )
            if ref_mask is None:
                ref_mask = mx.zeros((1, ref_latent.shape[1]), dtype=mx.bool_)
        elif not self.config.dit.use_caption_condition:
            # legacy speaker-only (use_speaker_condition=None, use_caption_condition=False)
            if ref_latent is None:
                ref_latent = mx.zeros(
                    # At least one full speaker patch, otherwise patching
                    # yields an empty sequence (v4 uses speaker_patch_size=4).
                    (
                        1,
                        self.config.dit.speaker_patch_size,
                        self.config.dit.latent_dim,
                    )
                )
            if ref_mask is None:
                ref_mask = mx.zeros((1, ref_latent.shape[1]), dtype=mx.bool_)

        # Determine sequence length
        if seconds is not None:
            # Manual duration
            clamped_seconds = min(max_seconds, max(min_seconds, float(seconds)))
            target_samples = int(clamped_seconds * self.config.sample_rate)
            latent_steps = math.ceil(
                target_samples / self.config.audio_downsample_factor
            )
        elif self.config.dit.use_duration_predictor:
            # Predict duration using the integrated predictor
            text_for_features = normalize_text(text).strip()
            token_count = int(text_mask.sum())
            has_speaker = bool(ref_mask is not None and mx.any(ref_mask))

            duration_features = build_duration_features(
                [text_for_features],
                token_counts=[token_count],
                max_text_len=self.config.max_text_length,
                has_speaker=[has_speaker],
            )

            # Encode conditions for duration prediction
            (
                text_state,
                text_mask_full,
                speaker_state,
                speaker_mask,
                caption_state_dur,
                caption_mask_dur,
            ) = self.model.encode_conditions_full(
                text_input_ids=text_input_ids,
                text_mask=text_mask,
                ref_latent=ref_latent,
                ref_mask=ref_mask,
                caption_input_ids=caption_input_ids,
                caption_mask=caption_mask,
            )

            has_speaker_arr = mx.array([has_speaker], dtype=mx.bool_)
            has_caption = bool(
                caption_input_ids is not None
                and caption_mask is not None
                and mx.any(caption_mask)
            )
            has_caption_arr = mx.array([has_caption], dtype=mx.bool_)
            pred_log_frames = self.model.predict_duration_log_frames(
                text_state=text_state,
                text_mask=text_mask_full,
                speaker_state=speaker_state,
                speaker_mask=speaker_mask,
                duration_features=duration_features,
                has_speaker=has_speaker_arr,
                caption_state=caption_state_dur,
                caption_mask=caption_mask_dur,
                has_caption=has_caption_arr,
            )
            pred_frames = float(mx.expm1(pred_log_frames[0]).item())
            scaled_frames = pred_frames * duration_scale
            min_frames = max(
                1,
                math.ceil(
                    min_seconds
                    * self.config.sample_rate
                    / self.config.audio_downsample_factor
                ),
            )
            max_frames = max(
                1,
                math.floor(
                    max_seconds
                    * self.config.sample_rate
                    / self.config.audio_downsample_factor
                ),
            )
            latent_steps = int(round(scaled_frames))
            latent_steps = max(min_frames, min(max_frames, latent_steps))
        else:
            # Fallback to 30 seconds
            latent_steps = self.config.sampler.sequence_length

        patched_steps = math.ceil(latent_steps / self.config.dit.latent_patch_size)

        sampler_cfg = dict(self.config.sampler.__dict__)
        # Remove sequence_length since we compute it dynamically
        sampler_cfg.pop("sequence_length", None)
        for k, v in sampling_kwargs.items():
            if k in sampler_cfg:
                sampler_cfg[k] = v

        # MeanFlow checkpoints bake CFG into distillation and use a dedicated
        # few-step sampler; sample_euler_meanflow ignores RF-only kwargs
        # (cfg_scale_*, t_schedule_mode, ...) still present in sampler_cfg.
        sampler_fn = (
            sample_euler_meanflow if self.config.dit.use_meanflow else sample_euler_cfg
        )
        latent_out = sampler_fn(
            model=self.model,
            text_input_ids=text_input_ids,
            text_mask=text_mask,
            ref_latent=ref_latent,
            ref_mask=ref_mask,
            caption_input_ids=caption_input_ids,
            caption_mask=caption_mask,
            rng_seed=rng_seed,
            latent_dim=self.config.dit.patched_latent_dim,
            sequence_length=patched_steps,
            **sampler_cfg,
        )

        return latent_out, latent_steps

    # ------------------------------------------------------------------
    # Main generate interface
    # ------------------------------------------------------------------

    def generate(
        self,
        text: str,
        voice: str | None = None,
        ref_audio: str | mx.array | list[str | mx.array] | None = None,
        caption: str | None = None,
        stream: bool = False,
        *,
        seed: int | None = None,
        **kwargs,
    ) -> Generator[GenerationResult, None, None]:
        # instruct is an alias for caption (mlx-audio convention)
        instruct = kwargs.pop("instruct", None)
        caption = caption or instruct
        if stream:
            raise NotImplementedError("Irodori-TTS streaming is not yet implemented.")

        if self.config.is_v5:
            yield from self._generate_v5(
                text, ref_audio=ref_audio, caption=caption, seed=seed, **kwargs
            )
            return

        if self.dacvae is None:
            raise ValueError(
                "Irodori-TTS requires DACVAE to be loaded. "
                "Use mlx_audio.tts.load(...) or set model.dacvae manually."
            )

        start_time = time.perf_counter()
        # Report real tokens, not the padded width.
        _, text_token_mask = self._prepare_text(text)
        token_count = int(text_token_mask.sum())

        # Encode reference audio if provided. A list/tuple encodes each clip
        # separately and concatenates them (v4 multi-clip cloning).
        ref_latent = None
        ref_mask = None
        if ref_audio is not None:
            refs = ref_audio if isinstance(ref_audio, (list, tuple)) else [ref_audio]
            audios = [self._load_ref_waveform(r) for r in refs]
            ref_latent, ref_mask = self._encode_ref_audios(
                audios, max_ref_seconds=kwargs.get("max_ref_seconds")
            )

        # Run diffusion sampler
        rng_seed = int(kwargs.pop("rng_seed", 0 if seed is None else seed))
        latent_out, latent_steps = self.generate_latents(
            text=text,
            ref_latent=ref_latent,
            ref_mask=ref_mask,
            caption=caption,
            rng_seed=rng_seed,
            seconds=kwargs.get("seconds"),
            duration_scale=float(kwargs.get("duration_scale", 1.0)),
            min_seconds=float(
                kwargs.get("min_seconds", self.config.sampler.min_seconds)
            ),
            max_seconds=float(
                kwargs.get("max_seconds", self.config.sampler.max_seconds)
            ),
            **{
                k: v
                for k, v in kwargs.items()
                if k
                not in (
                    "seconds",
                    "duration_scale",
                    "min_seconds",
                    "max_seconds",
                    "max_ref_seconds",
                )
            },
        )

        # Decode latent → waveform
        # latent_out: (1, T, latent_dim)
        latent_for_decode = mx.transpose(latent_out, (0, 2, 1))  # (1, latent_dim, T)
        # Use chunked decoding to avoid large ConvTranspose1d intermediates on
        # 16 GB unified-memory systems (stride-8 block creates a ~17 GB tensor
        # at T=750 in a single pass; 50-frame chunks keep it under ~1.2 GB).
        audio_out = self.dacvae.decode(latent_for_decode, chunk_size=50)  # (1, L, 1)
        audio_out = audio_out[:, :, 0]  # (1, L)
        mx.eval(audio_out)

        # Clamp to the predicted/manual duration, then trim trailing silence.
        # A silence point of 0 means the heuristic flagged the very first
        # window, which must not collapse the output to nothing.
        target_samples = latent_steps * self.config.audio_downsample_factor
        trim_samples = target_samples
        silence_samples = (
            _find_silence_point(latent_out[0]) * self.config.audio_downsample_factor
        )
        if silence_samples > 0:
            trim_samples = min(trim_samples, silence_samples)
        audio_out = audio_out[:, :trim_samples]

        audio = audio_out[0]  # (L,)
        samples = int(audio.shape[0])
        elapsed = max(time.perf_counter() - start_time, 1e-6)
        audio_duration_seconds = (
            samples / self.sample_rate if self.sample_rate > 0 else 0.0
        )

        h = int(audio_duration_seconds // 3600)
        m = int((audio_duration_seconds % 3600) // 60)
        s = int(audio_duration_seconds % 60)
        ms = int((audio_duration_seconds % 1) * 1000)
        duration_str = f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"

        yield GenerationResult(
            audio=audio,
            samples=samples,
            sample_rate=self.sample_rate,
            segment_idx=0,
            token_count=token_count,
            audio_duration=duration_str,
            real_time_factor=audio_duration_seconds / elapsed,
            prompt={"tokens": token_count, "tokens-per-sec": token_count / elapsed},
            audio_samples={"samples": samples, "samples-per-sec": samples / elapsed},
            processing_time_seconds=elapsed,
            peak_memory_usage=float(mx.get_peak_memory() / 1e9),
        )

    # ------------------------------------------------------------------
    # v5 pipeline
    # ------------------------------------------------------------------

    @property
    def _frames_per_second(self) -> float:
        return self.config.sample_rate / self.config.audio_downsample_factor

    def _v5_options(self, kwargs: dict) -> dict:
        """The checkpoint's sampling defaults with the call's overrides.

        A ``None`` override means "use the checkpoint's default", as upstream's
        request fields do. ``ref_normalize_db`` is the exception: there ``None``
        explicitly asks for no loudness normalization.
        """
        options = dict(self.config.sampler.__dict__)
        for key, value in kwargs.items():
            if key not in options:
                continue
            if value is None and key != "ref_normalize_db":
                continue
            options[key] = value
        return options

    def _v5_encode_caption(
        self, kind: str, caption: str, limit: int
    ) -> tuple[mx.array, mx.array]:
        """A caption behind its ``Voice: `` / ``Style: `` prefix, as the model
        is trained on it. The caption is tokenized as written; one that holds
        no text is masked out entirely, so the condition is simply missing."""
        ids, mask = encode_text_exact(
            f"{kind}: {caption}",
            self._get_tokenizer(),
            limit,
            add_bos=self.config.dit.text_add_bos,
            name=kind.lower(),
        )
        if not caption.strip():
            mask = mx.zeros_like(mask)
        return ids, mask

    def _v5_normalize_waveform(
        self,
        audio: mx.array,
        normalize_db: Optional[float],
        ensure_max: bool,
    ) -> mx.array:
        """Loudness-normalize a clip, as upstream's codec does before encoding
        it (-16 LUFS, followed by audiotools' ``ensure_max_of_audio``). Without
        a target only a clip that peaks above 1.0 is scaled down."""
        from mlx_audio.dsp import integrated_loudness

        wav = np.asarray(audio[0], dtype=np.float64)
        if normalize_db is not None and wav.size:
            sample_rate = int(self.config.sample_rate)
            # audiotools zero-pads a clip shorter than 0.5 s before measuring
            # it (0.4 s is the gating block size, not the minimum length) and
            # restores the length afterwards, so only the measurement sees the
            # padding.
            measured = wav
            duration = measured.shape[0] / sample_rate
            if duration < _V5_LOUDNESS_MIN_SECONDS:
                measured = np.pad(
                    measured,
                    (0, int((_V5_LOUDNESS_MIN_SECONDS - duration) * sample_rate)),
                )
            loudness = integrated_loudness(measured, sample_rate)
            # audiotools clamps a silent or near-silent measurement at -70 LUFS.
            if not np.isfinite(loudness) or loudness < -70.0:
                loudness = -70.0
            # The gain is applied here rather than through dsp.normalize_loudness
            # to skip its clipping warning: the peak scaling below handles that.
            wav = wav * 10.0 ** ((float(normalize_db) - loudness) / 20.0)
            ensure_max = True
        if ensure_max and wav.size:
            peak = float(np.max(np.abs(wav)))
            if np.isfinite(peak) and peak > 1.0:
                wav = wav / peak
        return mx.array(wav[None].astype(np.float32))

    def _v5_encode_waveform(self, audio: mx.array) -> mx.array:
        """DACVAE-encode one waveform (1, samples) to latents (1, frames, D).

        The codec zero-pads the tail to a whole frame and the frame count is
        kept as it returns it, so the last partial frame of a reference or of
        a continuation stays, as upstream does.
        """
        if self.dacvae is None:
            raise ValueError(
                "Encoding reference or continuation audio requires DACVAE."
            )
        latent = self.dacvae.encode(audio[:, :, None])  # (1, D, T) channels-first
        return mx.transpose(latent, (0, 2, 1))  # (1, T, D)

    def _v5_encode_reference(
        self,
        refs: list,
        *,
        max_ref_seconds: float,
        normalize_db: Optional[float],
        ensure_max: bool,
    ) -> tuple[mx.array, mx.array]:
        """Encode the speaker reference: each clip on its own, concatenated in
        input order and capped at ``max_ref_seconds``. v5 was trained on
        several short clips of one speaker concatenated that way."""
        sample_rate = int(self.config.sample_rate)
        hop = self.config.audio_downsample_factor
        max_frames = (
            None
            if max_ref_seconds <= 0
            else max(1, math.ceil(max_ref_seconds * sample_rate / hop))
        )
        pieces: list[mx.array] = []
        total = 0
        for ref in refs:
            audio = self._load_ref_waveform(ref)
            if len(refs) == 1 and max_ref_seconds > 0:
                audio = audio[:, : max(1, int(max_ref_seconds * sample_rate))]
            audio = self._v5_normalize_waveform(audio, normalize_db, ensure_max)
            latent = self._v5_encode_waveform(audio)
            if latent.shape[1] == 0:
                continue
            pieces.append(latent)
            total += int(latent.shape[1])
            if max_frames is not None and total >= max_frames:
                break
        if not pieces:
            raise ValueError("Reference audio produced an empty latent.")
        latent = mx.concatenate(pieces, axis=1)
        if max_frames is not None and latent.shape[1] > max_frames:
            latent = latent[:, :max_frames]
        return latent, mx.ones((1, latent.shape[1]), dtype=mx.bool_)

    # Loudness the codec normalizes to when nothing asks for another target.
    _V5_CODEC_NORMALIZE_DB = -16.0

    def _v5_encode_continuation(self, audio: str | mx.array) -> mx.array:
        """The whole audio a continuation follows, as latents (frames, D).

        Upstream encodes it through the codec's own default loudness target,
        independently of the reference's ``ref_normalize_db``, and the training
        latents were prepared at that same target.
        """
        waveform = self._load_ref_waveform(audio)
        waveform = self._v5_normalize_waveform(
            waveform, self._V5_CODEC_NORMALIZE_DB, True
        )
        latent = self._v5_encode_waveform(waveform)
        if latent.shape[1] == 0:
            raise ValueError("Continuation audio is empty.")
        return latent[0]

    def _v5_target_length(
        self,
        *,
        cond,
        new_ids: mx.array,
        seconds: Optional[float],
        duration_scale: float,
        min_seconds: float,
        max_seconds: float,
    ) -> tuple[int, int]:
        """``(frames to generate, audio samples to keep)``: the request's
        ``seconds``, else the duration predictor's estimate, within bounds."""
        sample_rate = int(self.config.sample_rate)
        hop = self.config.audio_downsample_factor
        max_samples = max(1, int(max_seconds * sample_rate))
        if seconds is not None:
            clamped = min(max_seconds, max(min_seconds, float(seconds)))
            target_samples = max(1, int(clamped * sample_rate))
            return math.ceil(target_samples / hop), target_samples
        if not self.config.dit.use_duration_predictor:
            raise ValueError(
                "This checkpoint has no duration predictor; pass seconds=..."
            )
        log_frames = self.model.duration_log_frames(cond, new_ids)
        predicted = float(mx.mean(mx.expm1(log_frames)).item())
        min_frames = max(1, math.ceil(min_seconds * sample_rate / hop))
        max_frames = max(1, max_samples // hop)
        target_frames = int(round(predicted * float(duration_scale)))
        target_frames = max(min_frames, min(max_frames, target_frames))
        return target_frames, min(target_frames * hop, max_samples)

    def _v5_decode(self, latent: mx.array, history: Optional[mx.array]) -> mx.array:
        """Decode generated latents (1, frames, D) to audio (1, samples).

        A continuation is decoded together with the last second of its
        preceding audio, which is then cut from the output, so there is no
        discontinuity at the seam.
        """
        assert self.dacvae is not None, "DACVAE not loaded"
        hop = self.config.audio_downsample_factor
        context_frames = 0
        if history is not None and history.shape[0] > 0:
            context_frames = min(int(self._frames_per_second), int(history.shape[0]))
            latent = mx.concatenate(
                [history[-context_frames:][None].astype(latent.dtype), latent], axis=1
            )
        # Chunked decoding keeps the ConvTranspose1d intermediates small enough
        # for 16 GB unified-memory machines.
        audio = self.dacvae.decode(mx.transpose(latent, (0, 2, 1)), chunk_size=50)
        audio = audio[:, :, 0]
        mx.eval(audio)
        return audio[:, context_frames * hop :]

    def _generate_latents_v5(
        self,
        text: str,
        *,
        options: dict,
        ref_audio: str | mx.array | list | None = None,
        ref_latent: mx.array | None = None,
        ref_mask: mx.array | None = None,
        caption: str | None = None,
        seed: int | None = None,
        **kwargs,
    ) -> tuple[mx.array, int, int, mx.array | None]:
        """Return sampled latents, target samples, new token count and decode history."""
        config = self.config
        dit = config.dit
        _check_v5_options(options, kwargs)

        if ref_latent is not None:
            if ref_audio is not None:
                raise ValueError("Supply only one of ref_audio and ref_latent.")
            if (
                ref_latent.ndim != 3
                or ref_latent.shape[0] != 1
                or ref_latent.shape[2] != dit.latent_dim
            ):
                raise ValueError(
                    f"ref_latent must have shape (1, frames, {dit.latent_dim})."
                )
            if ref_mask is None:
                ref_mask = mx.ones(ref_latent.shape[:2], dtype=mx.bool_)
            elif ref_mask.shape != ref_latent.shape[:2]:
                raise ValueError(
                    "ref_mask must match the first two dimensions of ref_latent."
                )
            else:
                ref_mask = ref_mask.astype(mx.bool_)
        elif ref_mask is not None:
            raise ValueError("ref_mask requires ref_latent.")
        uses_speaker = ref_audio is not None or (
            ref_mask is not None and bool(mx.any(ref_mask))
        )

        # Captions are tokenized as written (upstream only strips them to decide
        # whether a row has one at all).
        voice_caption = str(kwargs.get("voice_caption") or "")
        style_caption = str(kwargs.get("style_caption") or "")
        if caption:
            if uses_speaker and not style_caption.strip():
                style_caption = str(caption)
            elif not uses_speaker and not voice_caption.strip():
                voice_caption = str(caption)
        if uses_speaker and voice_caption.strip():
            raise ValueError(
                "A request takes its voice from one source: voice_caption cannot "
                "be combined with reference audio."
            )
        if dit.use_meanflow and voice_caption.strip():
            raise ValueError(
                "An exported v5 MeanFlow checkpoint does not accept a voice "
                "caption: it was distilled without one. Use reference audio, "
                "with a style caption if needed."
            )

        original_text = kwargs.get("original_text")
        continuation_audio = kwargs.get("continuation_audio")
        has_original = bool(original_text and str(original_text).strip())
        if has_original != (continuation_audio is not None):
            raise ValueError(
                "A continuation requires both original_text and continuation_audio."
            )

        # --- text and captions
        normalized = normalize_text_v5(str(text), preserve_tags=True)
        if not normalized.strip():
            raise ValueError("text became empty after normalization.")
        conditioning_text = normalized
        if has_original:
            # The model is conditioned on the original and the new text
            # together, joined without a separator.
            conditioning_text = (
                normalize_text_v5(str(original_text), preserve_tags=True) + normalized
            )
        conditioning_text = conditioning_text.strip()

        tokenizer = self._get_tokenizer()
        text_ids, text_mask = encode_text_exact(
            conditioning_text,
            tokenizer,
            config.max_text_length,
            add_bos=dit.text_add_bos,
            name="text",
        )
        if has_original:
            new_ids, new_mask = encode_text_exact(
                normalized.strip(),
                tokenizer,
                config.max_text_length,
                add_bos=dit.text_add_bos,
                name="text",
            )
        else:
            new_ids, new_mask = text_ids, text_mask
        token_count = int(new_mask.sum())

        voice_ids, voice_mask = self._v5_encode_caption(
            "Voice", voice_caption, config.max_voice_length
        )
        style_ids, style_mask = self._v5_encode_caption(
            "Style", style_caption, config.max_style_length
        )

        # --- speaker reference
        if ref_audio is not None:
            refs = ref_audio if isinstance(ref_audio, (list, tuple)) else [ref_audio]
            # None asks for the cap the checkpoint was trained with.
            requested_ref_seconds = kwargs.get("max_ref_seconds")
            ref_latent, ref_mask = self._v5_encode_reference(
                list(refs),
                max_ref_seconds=(
                    config.ref_max_seconds
                    if requested_ref_seconds is None
                    else float(requested_ref_seconds)
                ),
                normalize_db=options["ref_normalize_db"],
                ensure_max=bool(options["ref_ensure_max"]),
            )
        elif ref_latent is None:
            # One masked placeholder patch stands in for a missing reference.
            ref_latent = mx.zeros((1, dit.speaker_patch_size, dit.latent_dim))
            ref_mask = mx.zeros((1, dit.speaker_patch_size), dtype=mx.bool_)

        # --- preceding audio of a continuation
        history: Optional[mx.array] = None
        if continuation_audio is not None:
            preceding = self._v5_encode_continuation(continuation_audio)
            history = preceding[-config.max_prefix_frames :]

        # --- length bounds; history and target share the clip length
        frames_per_second = self._frames_per_second
        clip_seconds = config.max_clip_frames / frames_per_second
        max_seconds = options["max_seconds"]
        max_seconds = (
            clip_seconds
            if max_seconds is None
            else min(float(max_seconds), clip_seconds)
        )
        if history is not None and history.shape[0] > 0:
            max_seconds = min(
                max_seconds,
                (config.max_clip_frames - config.min_frames) / frames_per_second,
            )
        min_seconds = float(options["min_seconds"])
        if max_seconds < min_seconds:
            raise ValueError(
                f"max_seconds must be >= min_seconds, got min={min_seconds} "
                f"max={max_seconds}"
            )

        # --- conditions, first without the preceding audio: the duration
        # predictor does not use it and reads only the new text.
        cond = self.model.encode_conditions(
            text_ids=text_ids,
            text_mask=text_mask,
            voice_ids=voice_ids,
            voice_mask=voice_mask,
            style_ids=style_ids,
            style_mask=style_mask,
            ref_latent=ref_latent,
            ref_mask=ref_mask,
        )
        mx.eval(cond.text, cond.speaker, cond.voice, cond.style)

        duration_cond = cond
        if has_original:
            duration_cond = cond.with_text(
                self.model.encode_text(new_ids, new_mask), new_mask
            )
        target_frames, target_samples = self._v5_target_length(
            cond=duration_cond,
            new_ids=new_ids,
            seconds=kwargs.get("seconds"),
            duration_scale=float(options["duration_scale"]),
            min_seconds=min_seconds,
            max_seconds=max_seconds,
        )

        # --- encode the preceding audio now that the target length is known: a
        # shorter target leaves room for more history.
        if history is not None and history.shape[0] > 0:
            room = max(0, config.max_clip_frames - target_frames)
            cropped = history[max(0, int(history.shape[0]) - room) :]
            prefix, prefix_mask, prefix_positions, target_start = (
                self.model.encode_prefix(
                    cropped[None],
                    mx.ones((1, cropped.shape[0]), dtype=mx.bool_),
                )
            )
            cond = cond.with_prefix(prefix, prefix_mask, prefix_positions, target_start)
            mx.eval(cond.prefix)

        # --- sampling
        guidance = CfgGuidanceV5(
            scale_text=float(options["cfg_scale_text"]),
            scale_speaker=float(options["cfg_scale_speaker"]) if uses_speaker else 0.0,
            scale_voice=float(options["cfg_scale_voice"]),
            scale_style=float(options["cfg_scale_style"]),
            scale_tag=float(options["cfg_scale_tag"]),
            min_t=float(options["cfg_min_t"]),
            max_t=float(options["cfg_max_t"]),
            min_t_voice=float(options["cfg_min_t_voice"]),
            min_t_style=float(options["cfg_min_t_style"]),
            min_t_tag=float(options["cfg_min_t_tag"]),
        )
        untagged = None
        if not dit.use_meanflow and guidance.needs_tag_branch:
            stripped = tag_dropout_text(conditioning_text)
            if stripped is not None:
                untagged_ids, untagged_mask = encode_text_exact(
                    # Not stripped: upstream tokenizes the tag-dropped text as
                    # it comes out, so the branch differs from the full text
                    # only by the tags themselves.
                    stripped,
                    tokenizer,
                    config.max_text_length,
                    add_bos=dit.text_add_bos,
                    name="untagged text",
                )
                untagged = (
                    self.model.encode_text(untagged_ids, untagged_mask),
                    untagged_mask,
                )

        latent_mask = mx.ones((1, target_frames), dtype=mx.bool_)
        rng_seed = int(kwargs.pop("rng_seed", 0 if seed is None else seed))
        sampler_kwargs = {
            "num_steps": int(options["num_steps"]),
            "rng_seed": rng_seed,
        }
        if dit.use_meanflow:
            latent = sample_euler_meanflow_v5(
                self.model, cond, latent_mask, **sampler_kwargs
            )
        else:
            latent = sample_euler_rf_cfg_v5(
                self.model,
                cond,
                latent_mask,
                guidance=guidance,
                cfg_guidance_mode=str(options["cfg_guidance_mode"]),
                untagged_text=untagged,
                speaker_uncond_mode=str(options["speaker_uncond_mode"]),
                truncation_factor=options["truncation_factor"],
                rescale_k=options["rescale_k"],
                rescale_sigma=options["rescale_sigma"],
                # Without a speaker there are no speaker keys to scale.
                speaker_kv_scale=(
                    options["speaker_kv_scale"] if uses_speaker else None
                ),
                speaker_kv_max_layers=options["speaker_kv_max_layers"],
                speaker_kv_min_t=options["speaker_kv_min_t"],
                t_schedule_mode=str(options["t_schedule_mode"]),
                sway_coeff=float(options["sway_coeff"]),
                **sampler_kwargs,
            )
        return latent[:, :target_frames], target_samples, token_count, history

    def _generate_v5(
        self,
        text: str,
        **kwargs,
    ) -> Generator[GenerationResult, None, None]:
        """Synthesize one utterance with a v5 checkpoint."""
        if self.dacvae is None:
            raise ValueError(
                "Irodori-TTS requires DACVAE to be loaded. "
                "Use mlx_audio.tts.load(...) or set model.dacvae manually."
            )
        start_time = time.perf_counter()
        options = self._v5_options(kwargs)
        latent, target_samples, token_count, history = self._generate_latents_v5(
            text, options=options, **kwargs
        )

        # --- decode, then cut where the latent goes flat after the speech
        audio_out = self._v5_decode(latent, history)
        keep_samples = target_samples
        if bool(options["trim_tail"]):
            flattening = _find_silence_point(
                latent[0],
                window_size=max(1, int(options["tail_window_size"])),
                std_threshold=float(options["tail_std_threshold"]),
                mean_threshold=float(options["tail_mean_threshold"]),
            )
            flattening_samples = flattening * self.config.audio_downsample_factor
            if flattening_samples > 0:
                keep_samples = min(keep_samples, flattening_samples)
        audio = audio_out[:, :keep_samples][0]

        samples = int(audio.shape[0])
        elapsed = max(time.perf_counter() - start_time, 1e-6)
        audio_duration_seconds = (
            samples / self.sample_rate if self.sample_rate > 0 else 0.0
        )
        hours = int(audio_duration_seconds // 3600)
        minutes = int((audio_duration_seconds % 3600) // 60)
        seconds_part = int(audio_duration_seconds % 60)
        milliseconds = int((audio_duration_seconds % 1) * 1000)

        yield GenerationResult(
            audio=audio,
            samples=samples,
            sample_rate=self.sample_rate,
            segment_idx=0,
            token_count=token_count,
            audio_duration=(
                f"{hours:02d}:{minutes:02d}:{seconds_part:02d}.{milliseconds:03d}"
            ),
            real_time_factor=audio_duration_seconds / elapsed,
            prompt={"tokens": token_count, "tokens-per-sec": token_count / elapsed},
            audio_samples={"samples": samples, "samples-per-sec": samples / elapsed},
            processing_time_seconds=elapsed,
            peak_memory_usage=float(mx.get_peak_memory() / 1e9),
        )
