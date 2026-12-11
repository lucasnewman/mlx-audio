"""Speaker selection on Nemotron's 10 ms probability grid."""

import numpy as np


def arrival_order(activity, channels):
    """Order channels by first activity above 0.5, then channel index."""
    active = activity > 0.5
    onset = np.where(active.any(axis=0), active.argmax(axis=0), len(active))
    return sorted(channels, key=lambda ch: (onset[ch], ch))


def select_activity(probabilities, frames, speakers, limit, *, fallback):
    """Return channel IDs and 50 Hz target/background masks for one window."""
    probs = probabilities
    if len(probs) >= 2:
        probs = probs[: len(probs) // 2 * 2].reshape(-1, 2, probs.shape[1]).mean(axis=1)
    total = probs.sum(axis=0)
    active_frames = (probs > 0.5).sum(axis=0)
    if speakers is None:
        candidates = np.flatnonzero(active_frames >= 50)
        chosen = candidates[np.argsort(-total[candidates], kind="stable")[:limit]]
        # The reference keeps scores strictly above 0.5 after applying its limit.
        chosen = chosen[active_frames[chosen] > 50]
        if not len(chosen) and fallback:
            chosen = [total.argmax()]
    else:
        chosen = np.argsort(-total, kind="stable")[:speakers]
    channels = arrival_order(probs, chosen)
    if len(probs) < frames:
        probs = np.pad(probs, ((0, frames - len(probs)), (0, 0)), mode="edge")
    activity = probs[:frames].T
    target = activity[channels]
    background = np.zeros_like(target)
    for i, channel in enumerate(channels):
        others = np.arange(len(activity)) != channel
        if np.any(others):
            background[i] = activity[others].max(axis=0)
    return channels, target, background
