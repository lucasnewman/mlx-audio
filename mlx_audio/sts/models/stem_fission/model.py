# Copyright (c) 2026 Prince Canuma and contributors (https://github.com/Blaizzy/mlx-audio)
# Adapted from Meta FAIR Stem Fission (MIT License): https://github.com/facebookresearch/stem-fission

"""High-level MLX wrapper and chunked overlap-add pipeline for Meta FAIR Stem Fission."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio.sts.models.base import STSOutput

from .audio import reflect_pad_last, resample_waveform
from .config import CHANNELS, CHUNK_LENGTH, QUALITY, SAMPLE_RATE, ModelConfig
from .convert import _separator_group_key, sanitize_array, sanitize_key
from .encoder import AudioEncoder
from .separator import Separator


@dataclass
class StemFissionResult:
    """Result returned by :meth:`Model.separate` (channels-first ``[2, samples]`` stems)."""

    stems: dict[str, mx.array]
    sample_rate: int
    duration_seconds: float
    processing_time_seconds: float


class Model(nn.Module):
    """Meta FAIR Stem Fission source separation and vocal dereverb model for MLX."""

    output_suffix = "_separated"

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.encoder = AudioEncoder(config.encoder)
        self.separators = {
            _separator_group_key(group): Separator(config.separator)
            for group in config.separator_groups
        }
        self._group_stems: dict[str, tuple[str, ...]] = {
            _separator_group_key(group): tuple(group)
            for group in config.separator_groups
        }

    @property
    def sample_rate(self) -> int:
        return self.config.sample_rate

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """Accept either converted MLX safetensors or raw PyTorch-layout state dicts."""
        sanitized: dict[str, mx.array] = {}
        for key, value in weights.items():
            if "." in key:
                prefix, rest = key.split(".", 1)
                if prefix == "encoder":
                    new_key = f"encoder.{sanitize_key(rest)}"
                    sanitized[new_key] = sanitize_array(sanitize_key(rest), value)
                    continue
                if prefix == "separators" and "." in rest:
                    group_key, sub_key = rest.split(".", 1)
                    clean_sub = sanitize_key(sub_key)
                    sanitized[f"separators.{group_key}.{clean_sub}"] = sanitize_array(
                        clean_sub, value
                    )
                    continue
            clean_key = sanitize_key(key)
            sanitized[clean_key] = sanitize_array(clean_key, value)
        return sanitized

    def _active_groups(
        self, stems: tuple[str, ...]
    ) -> list[tuple[str, tuple[str, ...]]]:
        active = []
        for group_key, names in self._group_stems.items():
            if self.config.residual in stems or not set(names).isdisjoint(stems):
                active.append((group_key, names))
        return active

    def _resolve_stems_and_quality(
        self,
        stems: Iterable[str] | None,
        quality: str | None,
    ) -> tuple[tuple[str, ...], int, int]:
        selected = self.config.stems if stems is None else tuple(stems)
        if not selected:
            raise ValueError("stems must name at least one stem")
        unknown = set(selected) - set(self.config.stems)
        if unknown:
            raise ValueError(
                f"{self.config.model_name} separates {', '.join(self.config.stems)}, "
                f"not {', '.join(sorted(unknown))}"
            )
        q_name = self.config.default_quality if quality is None else quality
        if q_name not in QUALITY:
            raise ValueError(
                f"Unknown quality '{q_name}'. Choose from: {sorted(QUALITY)}"
            )
        passes, overlap = QUALITY[q_name]
        return selected, passes, overlap

    def _resample(
        self, waveform: mx.array, source_rate: int, target_rate: int
    ) -> mx.array:
        return resample_waveform(
            waveform,
            source_rate,
            target_rate,
            lowpass_filter_width=64,
            rolloff=0.95,
            resampling_method="sinc_interp_kaiser",
            beta=14.77,
        )

    def _window(
        self, length: int, *, first: bool, last: bool, overlap: int
    ) -> mx.array:
        fade = CHUNK_LENGTH // 10 if overlap > 1 else 0
        window = np.ones(length, dtype=np.float32)
        if not first and fade > 0:
            ramp_in = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            window[:fade] = ramp_in[:length]
        if not last and fade > 0:
            ramp_out = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            window[length - fade :] = ramp_out
        return mx.array(window)

    def _separate_chunk(
        self,
        chunk: mx.array,
        active_groups: list[tuple[str, tuple[str, ...]]],
        passes: int,
        *,
        clear_cache: bool = False,
    ) -> mx.array:
        samples = chunk.shape[-1]
        batched = chunk[None]
        features = self.encoder(batched)
        mx.eval(features)

        pad_right = CHUNK_LENGTH - samples
        if pad_right > 0:
            if self.config.extend_edges and samples > CHUNK_LENGTH // 2:
                batched = reflect_pad_last(batched, 0, pad_right)
            else:
                batched = mx.pad(batched, ((0, 0), (0, 0), (0, pad_right)))

        estimates = []
        for group_key, _ in active_groups:
            sep_out = self.separators[group_key](batched, features, passes=passes)
            mx.eval(sep_out)
            estimates.append(sep_out)
            if clear_cache:
                mx.clear_cache()

        del features
        if clear_cache:
            mx.clear_cache()
        return mx.concatenate(estimates, axis=1)[0, :, :, :samples]

    def _separate_song(
        self,
        mixture: mx.array,
        active_groups: list[tuple[str, tuple[str, ...]]],
        passes: int,
        overlap: int,
        *,
        clear_cache: bool = False,
    ) -> dict[str, mx.array]:
        samples = mixture.shape[-1]
        hop = CHUNK_LENGTH // overlap
        margin = CHUNK_LENGTH - hop
        padding = margin if self.config.extend_edges and samples > 2 * margin else 0
        if self.config.extend_edges:
            starts = list(range(0, padding + samples, hop))
        else:
            last = max(0, samples - CHUNK_LENGTH)
            starts = [*range(0, last, hop), last]

        padded = reflect_pad_last(mixture, padding, padding)
        total_len = padded.shape[-1]

        names = [name for _, group in active_groups for name in group]
        total = np.zeros((len(names), CHANNELS, total_len), dtype=np.float32)
        weight = np.zeros((total_len,), dtype=np.float32)

        for start in starts:
            end = min(start + CHUNK_LENGTH, total_len)
            window = self._window(
                end - start,
                first=(start == 0),
                last=(end == total_len),
                overlap=overlap,
            )
            chunk_est = self._separate_chunk(
                padded[:, start:end],
                active_groups,
                passes,
                clear_cache=clear_cache,
            )
            weighted = chunk_est * window[None, None, :]
            mx.eval(weighted)
            total[..., start:end] += np.asarray(weighted, dtype=np.float32)
            weight[start:end] += np.asarray(window, dtype=np.float32)

        averaged = total / weight[None, None, :]
        cropped = averaged[..., padding : padding + samples]
        return {name: mx.array(cropped[i]) for i, name in enumerate(names)}

    def separate(
        self,
        waveform: Union[mx.array, np.ndarray],
        sample_rate: int,
        *,
        stems: Iterable[str] | None = None,
        quality: str | None = None,
        clear_cache: bool = False,
    ) -> dict[str, mx.array]:
        """Separate a channels-first waveform ``[channels, samples]`` into stereo ``[2, samples]`` stems.

        Mono input is duplicated to stereo. Integer PCM is scaled to full-scale
        floating point, with unsigned samples centered at the dtype midpoint.
        """
        selected, passes, overlap = self._resolve_stems_and_quality(stems, quality)
        arr = waveform if isinstance(waveform, mx.array) else mx.array(waveform)
        if arr.ndim != 2 or arr.shape[0] not in (1, CHANNELS) or arr.shape[1] == 0:
            raise ValueError(
                f"expected a mono or stereo waveform [channels, samples], got {list(arr.shape)}"
            )
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        if mx.issubdtype(arr.dtype, mx.integer):
            # Scale before the STFT so its coefficients fit in float16.
            scale = float(1 << (arr.itemsize * 8 - 1))
            offset = scale if mx.issubdtype(arr.dtype, mx.unsignedinteger) else 0.0
            arr = (arr.astype(mx.float32) - offset) / scale
        else:
            arr = arr.astype(mx.float32)
        if arr.shape[0] == 1:
            arr = mx.concatenate((arr, arr), axis=0)

        active_groups = self._active_groups(selected)
        mixture = self._resample(arr, int(sample_rate), SAMPLE_RATE)
        estimates = self._separate_song(
            mixture,
            active_groups,
            passes,
            overlap,
            clear_cache=clear_cache,
        )

        out: dict[str, mx.array] = {}
        for name, estimate in estimates.items():
            resampled = self._resample(estimate, SAMPLE_RATE, int(sample_rate))
            diff = arr.shape[1] - resampled.shape[1]
            if diff > 0:
                resampled = mx.pad(resampled, ((0, 0), (0, diff)))
            elif diff < 0:
                resampled = resampled[:, : arr.shape[1]]
            out[name] = resampled

        if self.config.residual in selected:
            residual_sum = sum(out.values())
            out[self.config.residual] = arr - residual_sum

        return {name: out[name] for name in selected}

    def generate(
        self,
        audio: Union[str, Path, mx.array, np.ndarray],
        sample_rate: int | None = None,
        *,
        stems: Iterable[str] | None = None,
        quality: str | None = None,
        clear_cache: bool = False,
    ) -> STSOutput:
        """Standard ``mlx_audio.sts.generate`` entrypoint returning ``STSOutput``.

        Accepts a file path or a ``[samples]`` / ``[samples, channels]`` array and
        returns stereo ``[samples, 2]`` stems inside ``result.audios``.
        """
        if audio is None:
            raise ValueError("Input audio is required for separation")
        if isinstance(audio, (str, Path)):
            from mlx_audio import audio_io

            data, rate = audio_io.read(
                str(Path(audio).expanduser()), dtype="float32", always_2d=True
            )
            waveform = mx.array(data.T)
            sr = int(rate)
        else:
            if (
                sample_rate is None
                or int(sample_rate) != sample_rate
                or sample_rate <= 0
            ):
                raise ValueError(
                    "A positive integer sample_rate is required for arrays"
                )
            arr = audio if isinstance(audio, mx.array) else mx.array(audio)
            if arr.ndim == 1:
                waveform = arr[None, :]
            elif arr.ndim == 2:
                waveform = arr.T
            else:
                raise ValueError(
                    f"Expected [samples] or [samples, channels] audio, got {list(arr.shape)}"
                )
            sr = int(sample_rate)

        result_stems = self.separate(
            waveform,
            sr,
            stems=stems,
            quality=quality,
            clear_cache=clear_cache,
        )
        # Transpose to STSOutput's [samples, channels] contract.
        audios = {name: stem.T for name, stem in result_stems.items()}
        mx.eval(*audios.values())
        return STSOutput(sample_rate=sr, audios=audios)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        lazy: bool = False,
        strict: bool = True,
        **kwargs,
    ) -> "Model":
        """Load a converted MLX Stem Fission directory or Hugging Face repo ID."""
        from mlx_audio.sts.utils import load_model

        return load_model(model_path, lazy=lazy, strict=strict, **kwargs)


StemFission = Model
