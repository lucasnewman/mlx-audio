# Copyright (c) 2026 Prince Canuma and contributors (https://github.com/Blaizzy/mlx-audio)
# Adapted from Meta FAIR Stem Fission (MIT License): https://github.com/facebookresearch/stem-fission

"""Pure MLX DSP utilities matching Meta FAIR Stem Fission's torchaudio pipeline."""

import math
from functools import lru_cache

import mlx.core as mx
import numpy as np

from mlx_audio.dsp import hanning, mel_filters

from .config import (
    ENCODER_HOP_LENGTH,
    ENCODER_MEL_MEAN,
    ENCODER_MEL_STD,
    ENCODER_N_FFT,
    ENCODER_N_MELS,
    ENCODER_SAMPLE_RATE,
)

_RESAMPLE_CHUNK_FRAMES = 1 << 16


def reflect_pad_last(x: mx.array, pad_left: int, pad_right: int) -> mx.array:
    """Reflect-pad the last axis without boundary duplication (matches ``F.pad(..., 'reflect')``)."""
    if pad_left == 0 and pad_right == 0:
        return x
    length = x.shape[-1]
    if length <= 1:
        raise ValueError(
            f"Reflect padding requires last dimension > 1, got length {length}"
        )
    if pad_left < length and pad_right < length:
        parts = []
        if pad_left > 0:
            parts.append(x[..., 1 : pad_left + 1][..., ::-1])
        parts.append(x)
        if pad_right > 0:
            parts.append(x[..., -(pad_right + 1) : -1][..., ::-1])
        return mx.concatenate(parts, axis=-1)

    period = 2 * (length - 1)
    idx = np.arange(-pad_left, length + pad_right, dtype=np.int64) % period
    idx = np.where(idx >= length, period - idx, idx)
    return mx.take(x, mx.array(idx.astype(np.int32)), axis=-1)


@lru_cache(maxsize=8)
def periodic_hann_window(size: int) -> mx.array:
    """Cached periodic (DFT-even) Hann window matching ``torch.hann_window(size)``."""
    return hanning(size, periodic=True).astype(mx.float32)


@lru_cache(maxsize=4)
def _encoder_mel_fbanks() -> mx.array:
    """Slaney mel filterbank [n_freqs, n_mels] matching ``torchaudio.functional.melscale_fbanks``."""
    filters = mel_filters(
        sample_rate=ENCODER_SAMPLE_RATE,
        n_fft=ENCODER_N_FFT,
        n_mels=ENCODER_N_MELS,
        f_min=0.0,
        f_max=ENCODER_SAMPLE_RATE / 2,
        norm="slaney",
        mel_scale="slaney",
        precise=True,
    )
    return filters.T.astype(mx.float32)


def stft_batch(
    audio: mx.array,
    n_fft: int,
    hop_length: int,
    window: mx.array,
    center: bool = True,
) -> mx.array:
    """Batched STFT ``[N, samples]`` -> ``[N, frames, n_fft // 2 + 1]`` complex64."""
    x = audio.astype(mx.float32)
    if center:
        x = reflect_pad_last(x, n_fft // 2, n_fft // 2)
    else:
        x = mx.contiguous(x)
    batch, total = x.shape
    num_frames = 1 + (total - n_fft) // hop_length
    if num_frames <= 0:
        raise ValueError(
            f"Input length {total} is too short for n_fft={n_fft}, hop_length={hop_length}"
        )
    s0, s1 = total, 1
    frames = mx.as_strided(
        x,
        shape=(batch, num_frames, n_fft),
        strides=(s0, hop_length * s1, s1),
    )
    return mx.fft.rfft(frames * window.astype(mx.float32), axis=-1)


def istft_batch(
    spectrum: mx.array,
    n_fft: int,
    hop_length: int,
    window: mx.array,
    length: int,
) -> mx.array:
    """Batched centered iSTFT ``[N, n_fft // 2 + 1, frames]`` -> ``[N, length]`` float32.

    Matches ``torch.istft(..., center=True, length=length)`` least-squares COLA division
    by the summed squared window.
    """
    n_batch, _, num_frames = spectrum.shape
    w = window.astype(mx.float32)
    ola_len = (num_frames - 1) * hop_length + n_fft
    frames_time = mx.fft.irfft(spectrum.transpose(0, 2, 1), n=n_fft, axis=-1) * w

    frame_offsets = mx.arange(num_frames, dtype=mx.int32) * hop_length
    positions = frame_offsets[:, None] + mx.arange(n_fft, dtype=mx.int32)[None, :]
    positions_flat = positions.reshape(-1)

    window_sq = mx.tile(w * w, (num_frames,))
    window_sum = (
        mx.zeros((ola_len,), dtype=mx.float32).at[positions_flat].add(window_sq)
    )
    denom = mx.where(window_sum > 1e-10, window_sum, 1.0)

    # Flat scatter-add keeps overlap-add vectorized across all batch/stem/channel tracks.
    batch_offsets = mx.arange(n_batch, dtype=mx.int32)[:, None] * ola_len
    all_positions = (batch_offsets + positions_flat[None, :]).reshape(-1)
    reconstructed = (
        mx.zeros((n_batch * ola_len,), dtype=mx.float32)
        .at[all_positions]
        .add(frames_time.reshape(-1))
        .reshape(n_batch, ola_len)
    )
    reconstructed = reconstructed / denom[None, :]

    start = n_fft // 2
    end = start + length
    out = reconstructed[:, start:end]
    if out.shape[1] < length:
        out = mx.pad(out, ((0, 0), (0, length - out.shape[1])))
    return out


def log_mel_spectrogram(audio: mx.array) -> mx.array:
    """Maps mono ``audio`` ``[batch, samples]`` at 24 kHz to ``[batch, frames, 128]``."""
    padding = (ENCODER_N_FFT - ENCODER_HOP_LENGTH) // 2
    padded = reflect_pad_last(audio.astype(mx.float32), padding, padding)
    window = periodic_hann_window(ENCODER_N_FFT)
    spectrum = stft_batch(
        padded, ENCODER_N_FFT, ENCODER_HOP_LENGTH, window, center=False
    )
    magnitude = mx.sqrt(mx.square(spectrum.real) + mx.square(spectrum.imag) + 1e-9)
    mel = magnitude @ _encoder_mel_fbanks()
    return (mx.log(mx.maximum(mel, 1e-5)) - ENCODER_MEL_MEAN) / ENCODER_MEL_STD


@lru_cache(maxsize=16)
def _sinc_kernel(
    orig_rate: int,
    new_rate: int,
    lowpass_filter_width: int,
    rolloff: float,
    method: str,
    beta: float | None,
) -> tuple[mx.array, mx.array, int]:
    """Precompute ``torchaudio.functional.resample`` polyphase sinc kernel in float64."""
    gcd = math.gcd(int(orig_rate), int(new_rate))
    orig = int(orig_rate) // gcd
    new = int(new_rate) // gcd

    base_freq = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    taps = 2 * width + 1

    phases = np.arange(new, dtype=np.float64)
    first = (phases * orig // new).astype(np.int64)
    t = (first[:, None] + np.arange(taps, dtype=np.float64) - width) / orig - phases[
        :, None
    ] / new
    t = np.clip(t * base_freq, -lowpass_filter_width, lowpass_filter_width)

    if method == "sinc_interp_hann":
        window = np.cos(t * np.pi / lowpass_filter_width / 2.0) ** 2
    elif method == "sinc_interp_kaiser":
        b = 14.769656459379492 if beta is None else float(beta)
        arg = t / lowpass_filter_width
        rad = np.maximum(0.0, 1.0 - arg * arg)
        window = np.i0(b * np.sqrt(rad)) / np.i0(b)
    else:
        raise ValueError(f"Unsupported resampling method: {method}")

    # np.sinc(x) computes sin(pi*x)/(pi*x), matching torchaudio's sinc(pi * t).
    kernel = (np.sinc(t) * window * (base_freq / orig)).astype(np.float32)
    return (
        mx.array(kernel),
        mx.array(first.astype(np.int32)),
        width,
    )


def resample_waveform(
    waveform: mx.array,
    source_rate: int,
    target_rate: int,
    *,
    lowpass_filter_width: int = 6,
    rolloff: float = 0.99,
    resampling_method: str = "sinc_interp_hann",
    beta: float | None = None,
) -> mx.array:
    """Resample ``[..., samples]`` matching ``torchaudio.functional.resample``."""
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive integers")
    if source_rate == target_rate:
        return waveform.astype(mx.float32)

    gcd = math.gcd(int(source_rate), int(target_rate))
    orig = int(source_rate) // gcd
    new = int(target_rate) // gcd
    kernel, first, width = _sinc_kernel(
        orig, new, lowpass_filter_width, rolloff, resampling_method, beta
    )

    x = waveform.astype(mx.float32)
    leading = x.shape[:-1]
    in_len = x.shape[-1]
    flat = x.reshape(-1, in_len)
    padded = mx.pad(flat, ((0, 0), (width, width + orig)))
    taps = kernel.shape[1]
    offsets = mx.arange(taps, dtype=mx.int32)
    out_len = math.ceil(in_len * new / orig)

    chunks = []
    for start in range(0, out_len, _RESAMPLE_CHUNK_FRAMES):
        k = mx.arange(
            start, min(start + _RESAMPLE_CHUNK_FRAMES, out_len), dtype=mx.int32
        )
        phase = k % new
        idx = (k // new * orig + first[phase])[:, None] + offsets[None, :]
        # Gather along time axis: [batch, chunk, taps]
        gathered = mx.take(padded, idx.reshape(-1), axis=1).reshape(
            flat.shape[0], k.shape[0], taps
        )
        out_chunk = mx.sum(gathered * kernel[phase][None, :, :], axis=-1)
        mx.eval(out_chunk)
        chunks.append(out_chunk)

    out = mx.concatenate(chunks, axis=1) if chunks else padded[:, :0]
    return out.reshape(*leading, out_len)
