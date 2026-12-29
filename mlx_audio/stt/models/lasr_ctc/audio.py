"""NumPy log-mel features for MedASR."""

import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from mlx_audio.utils import from_dict


@dataclass(frozen=True)
class LasrFeatureExtractor:
    feature_size: int = 128
    sampling_rate: int = 16000
    win_length: int = 400
    hop_length: int = 160
    n_fft: int = 512

    @classmethod
    def from_model_path(
        cls, model_path: Path, *, feature_size: int | None = None
    ) -> "LasrFeatureExtractor":
        processor = model_path / "processor_config.json"
        preprocessor = model_path / "preprocessor_config.json"
        config = None
        if processor.is_file():
            config = json.loads(processor.read_text()).get("feature_extractor")
        if config is None and preprocessor.is_file():
            config = json.loads(preprocessor.read_text())
        config = config or {}
        if feature_size is not None:
            config.setdefault("feature_size", feature_size)
        return from_dict(cls, config)

    @cached_property
    def mel_filters(self) -> np.ndarray:
        # LASR's triangular filters have linear slopes in mel space.
        def mel(hz):
            return 1127.0 * np.log(1.0 + hz / 700.0)

        frequencies = np.linspace(0, self.sampling_rate / 2, self.n_fft // 2 + 1)
        bins = mel(frequencies)[:, None]
        edges = np.linspace(mel(125.0), mel(7500.0), self.feature_size + 2)
        left, center, right = edges[:-2], edges[1:-1], edges[2:]
        rising = (bins - left) / (center - left)
        falling = (right - bins) / (right - center)
        return np.maximum(0.0, np.minimum(rising, falling))

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        """Convert mono audio to float32 features shaped (1, frames, mel bins)."""
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim != 1 or audio.size < self.win_length:
            raise ValueError(
                f"Expected mono audio with at least {self.win_length} samples."
            )

        # Frame before zero-padding. The symmetric Hann window and FFT use float64.
        frames = np.lib.stride_tricks.sliding_window_view(audio, self.win_length)
        windowed = frames[:: self.hop_length] * np.hanning(self.win_length)
        power = np.abs(np.fft.rfft(windowed, n=self.n_fft)) ** 2
        features = np.log(np.maximum(power @ self.mel_filters, 1e-5))
        return features[None].astype(np.float32)
