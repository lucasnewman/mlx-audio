"""HunyuanVideo-Foley: sound for a silent video, from the picture and a text prompt.

The pipeline: SigLIP2 (what is on screen, 8 fps) and Synchformer (motion timing,
25 fps) read the video, CLAP reads the prompt, the XXL flow-matching transformer
generates 50 Hz audio latents, and a DAC VAE decoder turns them into 48 kHz mono
audio. Videos longer than 15 s are generated in overlapping windows and joined
with a crossfade.
"""

from __future__ import annotations

import glob
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio.tts.models.base import BaseModelArgs, GenerationResult

from . import video as vid
from .clap_text import ClapTextEncoder
from .dac import DEFAULT_DECODER_DIM, DEFAULT_DECODER_RATES, DACDecoder
from .generator import KEEP_FULL_PRECISION, FoleyConfig, HunyuanVideoFoley
from .siglip import SiglipVision
from .synchformer import SyncVisual

NEGATIVE_PROMPT = "noisy, harsh"  # upstream DEFAULT_NEGATIVE_PROMPT
TEXT_LENGTH = 77
AUDIO_FRAME_RATE = 50
TOKENIZER_DIR = "clap_tokenizer"

# Checkpoint files and the submodule each one loads into.
COMPONENT_FILES = (
    ("model-*.safetensors", "generator."),
    ("dac_decoder.safetensors", "dac."),
    ("clap_text.safetensors", "clap."),
    ("siglip2_vision.safetensors", "siglip."),
    ("synchformer_visual.safetensors", "sync."),
)


@dataclass
class ModelConfig(BaseModelArgs):
    model_type: str = "hunyuanvideo_foley"
    sample_rate: int = 48000
    generator: dict = field(default_factory=dict)
    quantization: Optional[dict] = None
    decoder_dim: int = DEFAULT_DECODER_DIM
    decoder_rates: list[int] = field(
        default_factory=lambda: list(DEFAULT_DECODER_RATES)
    )

    def __post_init__(self) -> None:
        if math.prod(self.decoder_rates) * AUDIO_FRAME_RATE != self.sample_rate:
            raise ValueError(
                "decoder_rates must map the 50 Hz Foley latents to sample_rate"
            )


def load_runtime_weights(model_path: Path) -> dict:
    """Load each component's safetensors under its submodule prefix."""
    model_path = Path(model_path)
    weights = {}
    for pattern, prefix in COMPONENT_FILES:
        files = sorted(glob.glob(str(model_path / pattern)))
        if not files:
            raise FileNotFoundError(f"{pattern} not found in {model_path}")
        for file in files:
            for key, value in mx.load(file).items():
                weights[prefix + key] = value
    return weights


def sigmas(steps: int, shift: float = 1.0) -> list[float]:
    s = [1.0 - i / steps for i in range(steps + 1)]
    if shift != 1.0:
        s = [shift * x / (1 + (shift - 1) * x) for x in s]
    return s


def sample(
    model_fn: Callable[[mx.array, mx.array, bool], mx.array],
    noise: mx.array,
    steps: int,
    guidance: float,
    solver: str = "euler",
    cfg_until: float = 1.0,
    on_step: Optional[Callable[[int], None]] = None,
) -> mx.array:
    """Integrate the flow from noise (sigma 1) to data (sigma 0).

    ``model_fn(x, t, guided)`` returns the velocity; ``guided`` asks for
    classifier-free guidance. ``solver``: ``"euler"`` (upstream) or ``"ab2"``
    (second-order Adams-Bashforth on the velocity: one model call per step,
    reusing the previous velocity). ``cfg_until``: the fraction of steps that
    use guidance; later steps run the conditional branch alone.
    """
    if solver not in ("euler", "ab2"):
        raise ValueError("solver must be 'euler' or 'ab2'")
    x = noise.astype(mx.bfloat16).astype(mx.float32)  # upstream draws bf16 noise
    s = sigmas(steps)
    last_cfg = int(round(steps * cfg_until)) if guidance > 1.0 else 0
    prev_v, prev_h = None, None
    for i in range(steps):
        t = mx.array([s[i] * 1000.0], dtype=mx.float32)
        v = model_fn(x, t, i < last_cfg)
        h = s[i + 1] - s[i]
        if solver == "ab2" and prev_v is not None:
            r = h / (2 * prev_h)
            x = x + h * ((1 + r) * v - r * prev_v)
        else:
            x = x + v * h
        prev_v, prev_h = v, h
        mx.eval(x, prev_v)
        if on_step is not None:
            on_step(i)
    return x


def _batched(fn, x: np.ndarray, batch: int, dtype=mx.float32) -> mx.array:
    outs = []
    for i in range(0, len(x), batch):
        y = fn(mx.array(x[i : i + batch]).astype(dtype)).astype(mx.float32)
        mx.eval(y)
        outs.append(y)
    return mx.concatenate(outs, axis=0)


def _clock(seconds: float) -> str:
    ms = int((seconds % 1) * 1000)
    return (
        f"{int(seconds // 3600):02d}:{int((seconds % 3600) // 60):02d}:"
        f"{int(seconds % 60):02d}.{ms:03d}"
    )


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.generator = HunyuanVideoFoley(FoleyConfig.from_dict(config.generator))
        self.dac = DACDecoder(
            latent_dim=self.generator.cfg.audio_vae_latent_dim,
            decoder_dim=config.decoder_dim,
            decoder_rates=config.decoder_rates,
            sample_rate=config.sample_rate,
        )
        self.clap = ClapTextEncoder()
        self.siglip = SiglipVision()
        self.sync = SyncVisual()
        self.sync_dtype = mx.bfloat16
        self.tokenizer = None

    @property
    def sample_rate(self) -> int:
        return self.config.sample_rate

    def model_quant_predicate(self, path: str, module: nn.Module) -> bool:
        """Only the generator is quantized; its timestep embedder and final layer
        stay in full precision (they move the output far more than the rest)."""
        if not path.startswith("generator."):
            return False
        return not path[len("generator.") :].startswith(KEEP_FULL_PRECISION)

    @staticmethod
    def post_load_hook(model: "Model", model_path: Path) -> "Model":
        from transformers import AutoTokenizer

        # Synchformer runs in bf16 as upstream's autocast does; SigLIP2 and CLAP
        # stay float32 (upstream runs them in float32).
        model.sync.set_dtype(model.sync_dtype)
        mx.eval(model.sync.parameters())
        model.tokenizer = AutoTokenizer.from_pretrained(
            str(Path(model_path) / TOKENIZER_DIR)
        )
        return model

    # ------------------------------------------------------------------ features

    def encode_text(
        self, prompt: str, negative_prompt: str
    ) -> tuple[mx.array, mx.array]:
        tokens = self.tokenizer(
            [negative_prompt, prompt], padding=True, return_tensors="np"
        )
        hidden = self.clap(
            mx.array(tokens["input_ids"]), mx.array(tokens["attention_mask"])
        )[:, :TEXT_LENGTH]
        mx.eval(hidden)
        return hidden[1:], hidden[:1]

    def encode_video(
        self, path: str, start: float, length: float
    ) -> tuple[mx.array, mx.array, float]:
        """SigLIP2 [1, T8, 768] and Synchformer [1, S*8, 768] features, and the
        audio length in seconds (Synchformer frames / 25, as upstream)."""
        siglip_frames, sync_frames = vid.read_frames(path, start, length)
        siglip_feat = _batched(self.siglip, siglip_frames, 4)[None]
        segments = vid.sync_segments(sync_frames)
        sync_feat = _batched(self.sync, segments, 2, self.sync_dtype)
        mx.clear_cache()
        return (
            siglip_feat,
            sync_feat.reshape(1, -1, sync_feat.shape[-1]),
            len(sync_frames) / vid.SYNC_FPS,
        )

    # ---------------------------------------------------------------- generation

    def generate_latents(
        self,
        siglip_feat: mx.array,
        sync_feat: mx.array,
        text_feat: mx.array,
        uncond_feat: mx.array,
        seconds: float,
        steps: int = 50,
        guidance: float = 4.5,
        seed: int = 0,
        solver: str = "euler",
        cfg_until: float = 1.0,
        on_step: Optional[Callable[[int], None]] = None,
    ) -> mx.array:
        """Audio latents [1, 128, seconds * 50] for one window of features."""
        g = self.generator
        length = round(seconds * AUDIO_FRAME_RATE)
        noise = mx.random.normal(
            (1, g.cfg.audio_vae_latent_dim, length), key=mx.random.key(seed)
        )
        clip_in = mx.concatenate(
            [g.empty_clip(1, siglip_feat.shape[1]), siglip_feat], axis=0
        )
        sync_in = mx.concatenate(
            [g.empty_sync(1, sync_feat.shape[1]), sync_feat], axis=0
        )
        text_in = mx.concatenate([uncond_feat, text_feat], axis=0)

        def model_fn(x: mx.array, t: mx.array, guided: bool) -> mx.array:
            if not guided:
                return g(x, t, siglip_feat, text_feat, sync_feat)
            v = g(mx.concatenate([x, x], 0), mx.repeat(t, 2), clip_in, text_in, sync_in)
            return v[:1] + guidance * (v[1:] - v[:1])

        return sample(model_fn, noise, steps, guidance, solver, cfg_until, on_step)

    def generate(
        self,
        video: str,
        text: str = "",
        *,
        start: float = 0.0,
        duration: Optional[float] = None,
        steps: int = 50,
        guidance: float = 4.5,
        seed: int = 0,
        solver: str = "euler",
        cfg_until: float = 1.0,
        negative_prompt: str = NEGATIVE_PROMPT,
        verbose: bool = False,
        **kwargs,
    ) -> Iterator[GenerationResult]:
        """Generate the soundtrack of ``video`` (from ``start``, for ``duration``
        seconds or to the end). Yields one result with 48 kHz mono audio."""
        if steps < 1:
            raise ValueError("steps must be at least 1")
        if not 0.0 < cfg_until <= 1.0:
            raise ValueError("cfg_until must be in (0, 1]")
        if start < 0:
            raise ValueError("start must be nonnegative")
        video = str(Path(video).expanduser())
        total = duration if duration is not None else vid.duration(video) - start
        if total <= 0:
            raise ValueError("nothing to generate: the window is empty")

        started = time.perf_counter()
        text_feat, uncond_feat = self.encode_text(text, negative_prompt)
        spans = vid.windows(total)
        pieces = []
        for k, (offset, length) in enumerate(spans):
            if verbose:
                print(
                    f"window {k + 1}/{len(spans)}: {start + offset:.2f}s +{length:.2f}s"
                )
            siglip_feat, sync_feat, seconds = self.encode_video(
                video, start + offset, length
            )
            latents = self.generate_latents(
                siglip_feat,
                sync_feat,
                text_feat,
                uncond_feat,
                seconds,
                steps=steps,
                guidance=guidance,
                seed=seed + k,
                solver=solver,
                cfg_until=cfg_until,
            )
            audio = self.dac.decode(latents)[0, 0]
            mx.eval(audio)
            pieces.append(np.asarray(audio)[: round(length * self.sample_rate)])
            del siglip_feat, sync_feat, latents, audio
            mx.clear_cache()

        waveform = vid.join(pieces, [s for s, _ in spans], total, self.sample_rate)
        if not np.isfinite(waveform).all():
            raise RuntimeError("HunyuanVideo-Foley produced non-finite audio")
        elapsed = time.perf_counter() - started
        samples = int(waveform.shape[0])
        audio_seconds = samples / self.sample_rate
        yield GenerationResult(
            audio=mx.array(waveform),
            samples=samples,
            sample_rate=self.sample_rate,
            segment_idx=0,
            token_count=int(round(audio_seconds * AUDIO_FRAME_RATE)),
            audio_duration=_clock(audio_seconds),
            real_time_factor=elapsed / max(audio_seconds, 1e-9),
            prompt={"video": video, "text": text, "seed": seed, "steps": steps},
            audio_samples={
                "samples": samples,
                "samples-per-sec": samples / max(elapsed, 1e-9),
                "windows": len(spans),
            },
            processing_time_seconds=elapsed,
            peak_memory_usage=mx.get_peak_memory() / 1e9,
        )


__all__ = ["Model", "ModelConfig", "load_runtime_weights", "sample", "sigmas"]
