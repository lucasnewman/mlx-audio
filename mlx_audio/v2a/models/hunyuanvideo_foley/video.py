"""Video frames for HunyuanVideo-Foley, sampled and preprocessed as upstream does.

SigLIP2 frames: 8 fps, resized to 512x512 (PIL bilinear). Synchformer frames:
25 fps, resized so the short side is 224 (PIL bicubic) and centre-cropped with
torchvision's rounding. Both are normalised to [-1, 1]. Frames are preprocessed
as they are decoded, so raw frames are never held in memory.
"""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

SIGLIP_FPS = 8
SYNC_FPS = 25
SYNC_SEGMENT = 16  # Synchformer frames per segment
SYNC_HOP = 8
WINDOW_SECONDS = 15.0  # the longest clip the model was trained on
OVERLAP_SECONDS = 1.0  # longer videos: windows overlap by this much and crossfade


def siglip_preprocess(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB frame -> [512, 512, 3] float32 in [-1, 1]."""
    from PIL import Image

    im = Image.fromarray(rgb).convert("RGB").resize((512, 512), Image.BILINEAR)
    return (np.asarray(im, dtype=np.float32) / 255.0 - 0.5) / 0.5


def sync_preprocess(rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB frame -> [224, 224, 3] float32 in [-1, 1]
    (Resize(224, BICUBIC) + CenterCrop(224))."""
    from PIL import Image

    h, w = rgb.shape[:2]
    nh, nw = (224, int(224 * w / h)) if h <= w else (int(224 * h / w), 224)
    im = np.asarray(
        Image.fromarray(rgb).resize((nw, nh), Image.BICUBIC), dtype=np.float32
    )
    top, left = int(round((nh - 224) / 2.0)), int(round((nw - 224) / 2.0))
    return (im[top : top + 224, left : left + 224] / 255.0 - 0.5) / 0.5


def sync_segments(frames: np.ndarray) -> np.ndarray:
    """[T, 224, 224, 3] -> [S, 16, 224, 224, 3]: 16-frame segments every 8 frames."""
    n = (len(frames) - SYNC_SEGMENT) // SYNC_HOP + 1
    if n < 1:
        raise ValueError("the video window is too short (needs at least 0.64 s)")
    return np.stack(
        [frames[i * SYNC_HOP : i * SYNC_HOP + SYNC_SEGMENT] for i in range(n)]
    )


def duration(path: str) -> float:
    """Length of the first video stream in seconds."""
    import av

    with av.open(path) as container:
        stream = container.streams.video[0]
        if stream.duration is not None and stream.time_base is not None:
            return float(stream.duration * stream.time_base)
        if container.duration is not None:
            return container.duration / 1_000_000
    raise ValueError(f"cannot read the duration of {path}")


def read_frames(path: str, start: float, length: float, workers: int = 6):
    """One decode pass for both streams. Returns
    (siglip [T8, 512, 512, 3], sync [T25, 224, 224, 3]) float32 arrays."""
    import av

    end = start + length
    plans = {
        "siglip": [start, 1.0 / SIGLIP_FPS, [], siglip_preprocess],
        "sync": [start, 1.0 / SYNC_FPS, [], sync_preprocess],
    }
    with ThreadPoolExecutor(workers) as pool, av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        if start > 0:
            container.seek(
                int(start / stream.time_base),
                stream=stream,
                backward=True,
                any_frame=False,
            )
        for frame in container.decode(stream):
            t = frame.time
            if t is None or t < 0:
                continue
            if t >= end:
                break
            rgb = None
            for plan in plans.values():
                future = None
                while t >= plan[0] and plan[0] < end:
                    if plan[0] >= start - 1e-6:
                        if rgb is None:
                            rgb = frame.to_ndarray(format="rgb24")
                        if future is None:
                            future = pool.submit(plan[3], rgb)
                        plan[2].append(future)
                    plan[0] += plan[1]
        siglip = [f.result() for f in plans["siglip"][2]]
        sync = [f.result() for f in plans["sync"][2]]
    if not siglip or not sync:
        raise ValueError("no video frames in the requested window")
    return np.stack(siglip), np.stack(sync)


def windows(seconds: float) -> list[tuple[float, float]]:
    """(start, length) windows of at most 15 s covering ``seconds``, overlapping by 1 s."""
    if seconds <= WINDOW_SECONDS:
        return [(0.0, seconds)]
    n = math.ceil((seconds - OVERLAP_SECONDS) / (WINDOW_SECONDS - OVERLAP_SECONDS))
    length = (seconds + (n - 1) * OVERLAP_SECONDS) / n  # equal windows, none tiny
    return [
        (round(k * (length - OVERLAP_SECONDS), 3), round(length, 3)) for k in range(n)
    ]


def join(
    pieces: list[np.ndarray], starts: list[float], seconds: float, sample_rate: int
) -> np.ndarray:
    """Overlap-add mono pieces with an equal-power crossfade over each overlap."""
    total = int(round(seconds * sample_rate))
    out = np.zeros(total, dtype=np.float32)
    fade = int(OVERLAP_SECONDS * sample_rate)
    for k, (piece, start) in enumerate(zip(pieces, starts)):
        a = int(round(start * sample_rate))
        piece = piece[: max(0, total - a)].astype(np.float32).copy()
        n = piece.shape[0]
        f = min(fade, n)
        if k > 0:
            piece[:f] *= np.sin(np.linspace(0, np.pi / 2, f, dtype=np.float32))
        if k < len(pieces) - 1:
            piece[n - f :] *= np.cos(np.linspace(0, np.pi / 2, f, dtype=np.float32))
        out[a : a + n] += piece
    return out
