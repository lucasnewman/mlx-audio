"""Chatterbox Turbo S3Gen reference mel, checked against the upstream recipe."""

import numpy as np

from mlx_audio.tts.models.chatterbox_turbo.models.s3gen.mel import (
    get_mel_basis,
    mel_spectrogram,
)


def test_mel_spectrogram_uses_periodic_hann_window():
    """resemble-ai/chatterbox ``s3gen/utils/mel.py`` builds its window with
    ``torch.hann_window(win_size)``, which is periodic (DFT-even)."""
    sr, n_fft, hop = 24000, 1920, 480
    rng = np.random.default_rng(0)
    t = np.arange(sr) / sr
    audio = (
        0.5 * np.sin(2 * np.pi * 440 * t)
        + 0.3 * np.sin(2 * np.pi * 3000 * t)
        + 0.05 * rng.standard_normal(t.size)
    ).astype(np.float32)

    def reference(window):
        pad = (n_fft - hop) // 2
        x = np.pad(audio.astype(np.float64), pad, mode="reflect")
        n_frames = 1 + (x.size - n_fft) // hop
        frames = np.stack([x[i * hop : i * hop + n_fft] for i in range(n_frames)])
        spec = np.sqrt(np.abs(np.fft.rfft(frames * window, axis=-1)) ** 2 + 1e-9)
        basis = np.asarray(get_mel_basis(n_fft, 80, sr, 0, 8000), np.float64)
        return np.log(np.maximum(basis @ spec.T, 1e-5))

    actual = np.asarray(mel_spectrogram(audio))[0]

    n = np.arange(n_fft)
    periodic = 0.5 - 0.5 * np.cos(2 * np.pi * n / n_fft)
    symmetric = 0.5 - 0.5 * np.cos(2 * np.pi * n / (n_fft - 1))
    np.testing.assert_allclose(actual, reference(periodic), atol=1e-3)
    assert not np.allclose(actual, reference(symmetric), atol=1e-3)
