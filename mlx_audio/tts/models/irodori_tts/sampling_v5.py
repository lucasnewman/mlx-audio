"""Samplers for Irodori-TTS v5: the RF Euler sampler with classifier-free
guidance on five conditions, and the few-step MeanFlow sampler.

MLX port of Irodori-TTS/irodori_tts/rf.py and meanflow.py (v5). Guidance
compares the prediction with a condition against the prediction without it:

    v = v(all) + sum_c scale_c * (v(all) - v(all except c))

Each condition has its own scale and its own interval of flow time, and the
tags inside the transcript get a scale of their own through one extra branch
(the transcript with every tag removed).

Unlike upstream, which stacks the branches of a step into one batched forward,
the branches run one after another here: dropping a condition only clears its
key mask, so every branch reuses the same projected keys and values, which keeps
peak memory at one branch instead of up to five.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import mlx.core as mx
import numpy as np

from .v5 import (
    CONDITION_NAMES,
    CONTEXT_ORDER,
    ContextKV,
    IrodoriDiTV5,
    KVPair,
    V5Conditions,
)

# Sampling starts just below t=1.
INITIAL_T = 0.999
# Flow time down to which speaker_kv_scale applies when nothing sets it.
DEFAULT_SPEAKER_KV_MIN_T = 0.9


@dataclass(frozen=True)
class CfgGuidanceV5:
    """Guidance scale and interval of every condition.

    A condition is guided on ``min_t <= t <= max_t`` of the flow time (t=1 is
    noise). The weak conditions start later: Voice, Style and the tags have
    their own ``min_t_*``, because the difference to their dropped branch
    concentrates at high noise.
    """

    scale_text: float = 3.0
    scale_speaker: float = 5.0
    scale_voice: float = 3.0
    scale_style: float = 5.0
    scale_tag: float = 5.0
    min_t: float = 0.5
    max_t: float = 1.0
    min_t_voice: float = 0.7
    min_t_style: float = 0.7
    min_t_tag: float = 0.7

    @property
    def tag_start(self) -> float:
        """Lower end of the tag interval; never below the text interval."""
        return max(float(self.min_t_tag), float(self.min_t))

    @property
    def needs_tag_branch(self) -> bool:
        """Whether tags need their own branch: their scale differs from the
        text scale, or their interval starts later than the text interval.
        Otherwise the tags simply follow the text."""
        text = max(0.0, float(self.scale_text))
        later = text > 0 and float(self.min_t_tag) > float(self.min_t)
        return float(self.scale_tag) != text or later

    def min_t_of(self, name: str) -> float:
        if name == "voice":
            return float(self.min_t_voice)
        if name == "style":
            return float(self.min_t_style)
        return float(self.min_t)


def time_schedule(
    num_steps: int, mode: str = "linear", sway_coeff: float = -1.0
) -> np.ndarray:
    """Flow times of the Euler steps, (num_steps + 1,), decreasing to 0."""
    mode_norm = str(mode).strip().lower()
    coeff = float(sway_coeff)
    if not math.isfinite(coeff):
        raise ValueError(f"sway_coeff must be finite, got {sway_coeff!r}.")
    u = np.linspace(0.0, 1.0, num_steps + 1, dtype=np.float64)
    if mode_norm == "sway":
        # F5-TTS-style Sway Sampling: a negative coefficient densifies the
        # noise side of the schedule (the early steps).
        u = np.clip(u + coeff * (np.cos(0.5 * np.pi * u) + u - 1.0), 0.0, 1.0)
    elif mode_norm != "linear":
        raise ValueError(
            f"Unsupported t_schedule_mode={mode!r}. Expected 'linear' or 'sway'."
        )
    schedule = (1.0 - u) * INITIAL_T
    if not np.all(schedule[:-1] > schedule[1:]):
        raise ValueError(
            "t_schedule must be strictly decreasing; adjust num_steps or sway_coeff."
        )
    return schedule.astype(np.float32)


def temporal_score_rescale(
    v_pred: mx.array,
    x_t: mx.array,
    t: float,
    rescale_k: float,
    rescale_sigma: float,
) -> mx.array:
    """Temporal score rescaling from https://arxiv.org/pdf/2510.01184."""
    if t >= 1.0:
        return v_pred
    one_minus_t = 1.0 - t
    snr = (one_minus_t * one_minus_t) / (t * t)
    sigma_sq = float(rescale_sigma) * float(rescale_sigma)
    ratio = (snr * sigma_sq + 1.0) / (snr * sigma_sq / float(rescale_k) + 1.0)
    return (ratio * (one_minus_t * v_pred + x_t) - x_t) / one_minus_t


def _scale_kv(
    kv: List[KVPair], scale: float, max_layers: Optional[int]
) -> List[KVPair]:
    """Scale the keys and values of the first ``max_layers`` blocks (all of
    them without one). MLX arrays are immutable, so this returns a new list."""
    limit = len(kv) if max_layers is None else max(0, min(int(max_layers), len(kv)))
    return [
        (k * scale, v * scale) if index < limit else (k, v)
        for index, (k, v) in enumerate(kv)
    ]


def _tag_coefficients(
    guidance: CfgGuidanceV5, text_scale: float, times: List[float]
) -> List[float]:
    """Per-step coefficient of the tag difference ``v(full) - v(untagged)``.

    ``text * (full - null)`` decomposes into ``text_t * (untagged - null)`` and
    ``tag_t * (full - untagged)`` with per-step scales that are zero outside
    each interval; this is ``tag_t - text_t``.
    """
    tag_start = guidance.tag_start
    return [
        (guidance.scale_tag if tag_start <= t <= guidance.max_t else 0.0)
        - (text_scale if guidance.min_t <= t <= guidance.max_t else 0.0)
        for t in times
    ]


def sample_euler_rf_cfg_v5(
    model: IrodoriDiTV5,
    cond: V5Conditions,
    latent_mask: mx.array,
    *,
    guidance: Optional[CfgGuidanceV5] = None,
    cfg_guidance_mode: str = "independent",
    num_steps: int = 40,
    rng_seed: int = 0,
    untagged_text: Optional[Tuple[mx.array, mx.array]] = None,
    speaker_uncond_mode: str = "mask",
    truncation_factor: Optional[float] = None,
    rescale_k: Optional[float] = None,
    rescale_sigma: Optional[float] = None,
    speaker_kv_scale: Optional[float] = None,
    speaker_kv_max_layers: Optional[int] = None,
    speaker_kv_min_t: Optional[float] = None,
    step_callback: Optional[Callable[[int, int], None]] = None,
    t_schedule_mode: str = "linear",
    sway_coeff: float = -1.0,
    **_ignored,
) -> mx.array:
    """Euler sampling over the RF ODE with CFG on text, speaker, Voice, Style
    and the transcript's tags.

    ``latent_mask`` (B, S) marks the frames to generate. ``untagged_text`` is
    the transcript without its tags, as ``(states, mask)``; with it the tags are
    guided by their own scale and interval. Rows without tags have an empty
    untagged mask and receive no tag correction.
    """
    guidance = CfgGuidanceV5() if guidance is None else guidance
    mode = str(cfg_guidance_mode).strip().lower()
    if mode not in {"independent", "alternating"}:
        raise ValueError(
            f"Unsupported cfg_guidance_mode={cfg_guidance_mode!r}. "
            "Expected one of: independent, alternating."
        )
    speaker_uncond_mode = str(speaker_uncond_mode).strip().lower()
    if speaker_uncond_mode not in {"mask", "noise"}:
        raise ValueError(
            f"speaker_uncond_mode must be 'mask' or 'noise', got {speaker_uncond_mode!r}"
        )
    for name in ("min_t", "max_t", "min_t_voice", "min_t_style", "min_t_tag"):
        if not math.isfinite(float(getattr(guidance, name))):
            raise ValueError(f"cfg_{name} must be finite.")

    batch = int(latent_mask.shape[0])
    mx.random.seed(int(rng_seed))
    x_t = mx.random.normal((batch, int(latent_mask.shape[1]), model.cfg.latent_dim))
    if truncation_factor is not None:
        x_t = x_t * float(truncation_factor)

    # Guided conditions: a positive scale and at least one row that has them.
    scales: Dict[str, float] = {}
    for name in CONDITION_NAMES:
        scale = float(getattr(guidance, "scale_" + name))
        if scale > 0 and bool(mx.any(getattr(cond, name + "_mask"))):
            scales[name] = scale

    schedule = time_schedule(num_steps, t_schedule_mode, sway_coeff)
    times = [float(t) for t in schedule[:-1]]
    tag_coefs = _tag_coefficients(guidance, scales.get("text", 0.0), times)

    # Projected condition keys/values. Every branch shares them except the two
    # that change a condition's states rather than only its mask.
    kv: ContextKV = model.project_context(cond)
    kv_text_untagged: Optional[List[KVPair]] = None
    kv_speaker_noise: Optional[List[KVPair]] = None
    mask_cond = cond.context_mask()
    mask_drop = {name: cond.drop(name).context_mask() for name in CONDITION_NAMES}
    mask_tag: Optional[mx.array] = None
    tag_rows = None

    if untagged_text is not None and any(coef != 0.0 for coef in tag_coefs):
        tag_rows = mx.any(untagged_text[1], axis=1)
        if bool(mx.any(tag_rows)):
            scales["tag"] = float(guidance.scale_tag)
            plain = cond.with_text(untagged_text[0], untagged_text[1])
            kv_text_untagged = model.project_condition("text", plain.text)
            mask_tag = plain.context_mask()

    if speaker_uncond_mode == "noise" and bool(mx.any(cond.speaker_mask)):
        noise = mx.random.normal(cond.speaker.shape, dtype=mx.float32)
        deviation = mx.maximum(cond.speaker.astype(mx.float32).std(), 1e-6)
        noisy = (noise * deviation).astype(cond.speaker.dtype)
        kv_speaker_noise = model.project_condition("speaker", noisy)
        # Only the states change; missing references and padding stay masked.
        mask_drop["speaker"] = mask_cond

    speaker_kv_min_t = (
        DEFAULT_SPEAKER_KV_MIN_T
        if speaker_kv_min_t is None
        else float(speaker_kv_min_t)
    )
    # A threshold above the first step is never crossed on the way down.
    speaker_kv_active = (
        speaker_kv_scale is not None and float(schedule[0]) >= speaker_kv_min_t
    )
    if speaker_kv_active:
        kv["speaker"] = _scale_kv(
            kv["speaker"], float(speaker_kv_scale), speaker_kv_max_layers
        )
        if kv_speaker_noise is not None:
            kv_speaker_noise = _scale_kv(
                kv_speaker_noise, float(speaker_kv_scale), speaker_kv_max_layers
            )

    for name in ("text", "speaker", "voice", "style", "prefix"):
        mx.eval(kv[name])

    # Conditions guided at each step; the tag term is active where its
    # coefficient is nonzero.
    active_per_step: List[Tuple[str, ...]] = []
    for index, t in enumerate(times):
        active = tuple(
            name
            for name in scales
            if (
                tag_coefs[index] != 0.0
                if name == "tag"
                else guidance.min_t_of(name) <= t <= guidance.max_t
            )
        )
        active_per_step.append(active)
    # Both text differences belong to the same turn in alternating mode.
    alternating_names = [
        name
        for name in CONDITION_NAMES
        if name in scales or (name == "text" and "tag" in scales)
    ]

    def branch_kv(branch: Optional[str]) -> ContextKV:
        text = kv_text_untagged if branch == "tag" else kv["text"]
        speaker = (
            kv_speaker_noise
            if branch == "speaker" and kv_speaker_noise is not None
            else kv["speaker"]
        )
        return {
            "text": text,
            "speaker": speaker,
            "voice": kv["voice"],
            "style": kv["style"],
            "prefix": kv["prefix"],
        }

    def branch_mask(branch: Optional[str]) -> mx.array:
        if branch is None:
            return mask_cond
        if branch == "tag":
            return mask_tag
        return mask_drop[branch]

    def evaluate(branch: Optional[str], t_arr: mx.array) -> mx.array:
        return model.velocity(
            x_t,
            t_arr,
            branch_kv(branch),
            branch_mask(branch),
            cond.target_start,
            latent_mask,
        )

    for index in range(num_steps):
        if step_callback is not None:
            step_callback(index, num_steps)
        t = float(schedule[index])
        t_next = float(schedule[index + 1])
        t_arr = mx.full((batch,), t, dtype=mx.float32)
        active = active_per_step[index]

        if active and mode == "alternating":
            # One guided condition per step, in turn; the tag term rides on the
            # text turn.
            turns = [
                name
                for name in alternating_names
                if name in active or (name == "text" and "tag" in active)
            ]
            turn = turns[index % len(turns)]
            active = tuple(
                name
                for name in active
                if name == turn or (turn == "text" and name == "tag")
            )

        full = evaluate(None, t_arr)
        velocity = full
        for name in active:
            # Compare against the fully conditioned prediction, never the running sum.
            delta = full - evaluate(name, t_arr)
            if name == "tag" and batch > 1:
                delta = mx.where(tag_rows[:, None, None], delta, 0.0)
            scale = tag_coefs[index] if name == "tag" else scales[name]
            velocity = velocity + scale * delta

        if rescale_k is not None and rescale_sigma is not None:
            velocity = temporal_score_rescale(
                velocity, x_t, t, float(rescale_k), float(rescale_sigma)
            )

        if speaker_kv_active and t_next < speaker_kv_min_t:
            inverse = 1.0 / float(speaker_kv_scale)
            kv["speaker"] = _scale_kv(kv["speaker"], inverse, speaker_kv_max_layers)
            if kv_speaker_noise is not None:
                kv_speaker_noise = _scale_kv(
                    kv_speaker_noise, inverse, speaker_kv_max_layers
                )
            speaker_kv_active = False

        x_t = x_t + velocity * (t_next - t)
        mx.eval(x_t)

    if step_callback is not None:
        step_callback(num_steps, num_steps)
    return x_t


def sample_euler_meanflow_v5(
    model: IrodoriDiTV5,
    cond: V5Conditions,
    latent_mask: mx.array,
    *,
    num_steps: int = 4,
    rng_seed: int = 0,
    step_callback: Optional[Callable[[int, int], None]] = None,
    **_ignored,
) -> mx.array:
    """Linear MeanFlow sampler from flow time 1 to 0 (default: 4 NFE).

    A MeanFlow checkpoint has classifier-free guidance baked into its
    distillation, so it runs one conditional branch per step and ignores the
    RF-only controls (accepted and dropped through ``**_ignored`` so a caller
    can pass one shared kwargs dict).
    """
    if not model.cfg.use_meanflow:
        raise ValueError("sample_euler_meanflow_v5 requires a MeanFlow model.")
    if num_steps <= 0:
        raise ValueError(f"MeanFlow num_steps must be positive, got {num_steps}.")

    batch = int(latent_mask.shape[0])
    mx.random.seed(int(rng_seed))
    x_t = mx.random.normal((batch, int(latent_mask.shape[1]), model.cfg.latent_dim))

    kv = model.project_context(cond)
    context_mask = cond.context_mask()
    for name in CONTEXT_ORDER:
        mx.eval(kv[name])

    schedule = np.linspace(1.0, 0.0, num_steps + 1, dtype=np.float32)
    for index in range(num_steps):
        if step_callback is not None:
            step_callback(index, num_steps)
        t = float(schedule[index])
        t_next = float(schedule[index + 1])
        velocity = model.velocity(
            x_t,
            mx.full((batch,), t, dtype=mx.float32),
            kv,
            context_mask,
            cond.target_start,
            latent_mask,
            delta_t=mx.full((batch,), t - t_next, dtype=mx.float32),
        )
        x_t = x_t + velocity * (t_next - t)
        mx.eval(x_t)

    if step_callback is not None:
        step_callback(num_steps, num_steps)
    return x_t
