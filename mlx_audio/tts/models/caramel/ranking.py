# Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so)
# Adapted from naklecha/caramel-2 (Apache-2.0). See README.md.
# Modified for MLX Audio's checkpoint loader and generation API.

import numpy as np
from scipy import signal


def _score_candidates(candidates: list, ref_feat: np.ndarray, sr: int) -> int:
    """Rank batched candidates by single-voice clarity, clean pauses, speaker match, and pace consensus."""
    if len(candidates) == 1:
        return 0

    if ref_feat.ndim == 1:
        ref_vec = ref_feat.astype(np.float32)
    else:
        ref_flat = ref_feat.reshape(-1, ref_feat.shape[-1]).astype(np.float32)
        ref_norms = np.linalg.norm(ref_flat, axis=1)
        ref_vec = ref_flat[ref_norms >= np.percentile(ref_norms, 25)].mean(axis=0)
    ref_vec = ref_vec / (np.linalg.norm(ref_vec) + 1e-8)

    sos_voice = signal.butter(3, [80.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    sos_mid = signal.butter(3, [150.0, 3400.0], btype="bandpass", fs=sr, output="sos")
    win, hop, nfft = int(0.030 * sr), int(0.010 * sr), 4096
    lag_lo, lag_hi, fry_lag = int(sr / 400), int(sr / 65), int(sr / 79)

    clean_durs = [len(w) / sr for _, w, stopped in candidates if stopped]
    all_durs = [len(w) / sr for _, w, _ in candidates]
    med_dur = float(np.median(clean_durs if clean_durs else all_durs))

    best_idx, best_score = 0, -1e9
    for idx, (patches_np, wav, stopped) in enumerate(candidates):
        dur = len(wav) / sr
        if len(wav) < win * 4:
            continue

        # 1. Single-voice harmonic clarity (HNR) & creaky vocal fry penalty
        band = signal.sosfilt(sos_voice, wav).astype(np.float32)
        frames = np.lib.stride_tricks.sliding_window_view(band, win)[::hop]
        frms = np.sqrt(np.mean(frames * frames, axis=1))
        p90 = float(np.percentile(frms, 90)) + 1e-8
        voiced = frames[frms > max(0.012, 0.25 * p90)]
        if len(voiced) >= 4:
            v = voiced - voiced.mean(axis=1, keepdims=True)
            spec = np.fft.rfft(v, n=nfft, axis=1)
            ac = np.fft.irfft(
                spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1
            )
            e0 = ac[:, 0:1] + 1e-8
            r_win = ac[:, lag_lo:lag_hi] / e0
            peaks = r_win.max(axis=1)
            peak_lags = r_win.argmax(axis=1) + lag_lo
            hnr = float(np.median(peaks))
            fry_frac = float(np.mean(peak_lags > fry_lag))
        else:
            hnr, fry_frac = 0.0, 1.0

        # 2. Pause-gap crosstalk / background murmur penalty
        mid = signal.sosfilt(sos_mid, wav).astype(np.float32)
        m_frames = np.lib.stride_tricks.sliding_window_view(mid, win)[::hop]
        mrms = np.sqrt(np.mean(m_frames * m_frames, axis=1))
        inner = mrms[15:-15] if len(mrms) > 40 else mrms
        mp90 = float(np.percentile(inner, 90)) + 1e-8
        quiet = inner[inner <= np.percentile(inner, 35)]
        bleed = float(np.percentile(quiet, 75)) / mp90 if len(quiet) else 0.0
        bleed_pen = max(0.0, bleed - 0.03)

        # 3. Speaker timbre fidelity in latent patch space
        flat = patches_np.reshape(-1, patches_np.shape[-1]).astype(np.float32)
        norms = np.linalg.norm(flat, axis=1)
        active = flat[norms >= np.percentile(norms, 25)] if len(flat) > 4 else flat
        cand_vec = active.mean(axis=0)
        sim = float(np.dot(cand_vec, ref_vec) / (np.linalg.norm(cand_vec) + 1e-8))

        # 4. Batch duration consensus & clean stop
        dur_dev = abs(dur - med_dur) / max(med_dur, 1.0)
        stop_pen = 0.0 if stopped else 3.5

        score = (
            2.6 * hnr
            - 2.2 * fry_frac
            - 3.5 * bleed_pen
            + 1.6 * sim
            - 2.2 * dur_dev
            - stop_pen
        )
        if score > best_score:
            best_score, best_idx = score, idx

    return best_idx
