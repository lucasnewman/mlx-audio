# Copyright 2026 Cloudy Softwares Inc. (https://cloudy.so)
# Adapted from naklecha/caramel-2 (Apache-2.0). See README.md.
# Modified for MLX Audio's checkpoint loader and generation API.

"""Caramel-2: speech generation with cached voice prefixes and a causal vocoder."""

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Tuple

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from tokenizers import Tokenizer

from ..base import BaseModelArgs, GenerationResult
from .backbone import CaramelAcousticModel
from .ranking import _score_candidates
from .vocoder import CaramelVocoder

VOICES = ("caramel-2-female", "caramel-2-male")
STYLES = {
    "normal": "",
    "thinking": "thoughtful and warm, speaking clearly with little pauses",
    "happy": "warm, smiling, cheerful tone",
    "excited": "joyful, warm and animated, speaking clearly at an easy pace",
    "serious": "serious, lower pitched, slow and restrained",
    "shout": "shouting loudly, projecting the voice over a long distance",
}
SCHEDULES = {
    "cosine125_180": ("cosine", 1.25, 1.80),
    "cosine130_185": ("cosine", 1.30, 1.85),
    "linear120_185": ("linear", 1.20, 1.85),
    "flat125": ("flat", 1.25, 1.25),
}

BOS_ID = 1
AUDIO_START_ID = 101
PAUSE_TOKENS = {"<p:200>": 73442, "<p:500>": 73443, "<p:900>": 73444}
PAUSE_RE = re.compile("(" + "|".join(map(re.escape, PAUSE_TOKENS)) + ")")


class CaramelTokenizer:
    def __init__(self, path: Path):
        self._tok = Tokenizer.from_file(str(path))

    def encode(self, text: str) -> List[int]:
        text = re.sub(r"\s+", " ", text.strip())
        if not text:
            raise ValueError("Input text cannot be empty.")
        ids = [BOS_ID]
        for chunk in PAUSE_RE.split(text):
            if chunk in PAUSE_TOKENS:
                ids.append(PAUSE_TOKENS[chunk])
            elif chunk.strip():
                ids.extend(
                    self._tok.encode(chunk.strip(), add_special_tokens=False).ids
                )
        return ids


def _guidance_schedule(
    n_steps: int, name: str = "cosine125_180"
) -> Tuple[np.ndarray, np.ndarray, int]:
    kind, lo, hi = SCHEDULES[name]
    t = np.linspace(1.0, 0.0, n_steps + 1, dtype=np.float32)
    t = t + (np.cos(math.pi / 2.0 * t) - 1.0 + t)
    zero = max(1, int((n_steps + 1) * 0.04))
    w = [0.0] * zero
    for i in range(n_steps - zero):
        u = i / max(1, n_steps - zero - 1)
        if kind == "cosine":
            u = (1.0 - math.cos(math.pi * u)) / 2.0
        elif kind == "flat":
            u = 0.0
        w.append(lo + (hi - lo) * u)
    return t, np.array(w, dtype=np.float32), zero


def load_runtime_weights(model_path: Path) -> dict:
    # The other two safetensors contain prefix caches and a separate decoder,
    # not shards of the acoustic model.
    for name in (
        "model.safetensors",
        "tokenizer.json",
        "voices.safetensors",
        "vocoder.safetensors",
    ):
        if not (model_path / name).is_file():
            raise FileNotFoundError(model_path / name)
    return mx.load(str(model_path / "model.safetensors"))


@dataclass
class ModelConfig(BaseModelArgs):
    backbone: dict
    encoder: dict
    flow: dict
    patch_size: int
    feat_dim: int
    max_length: int
    fsq_dim: int
    fsq_scale: int
    vocoder_rates: list[int]
    sample_rate: int = 48000
    model_type: str = "caramel"


class Model(CaramelAcousticModel):
    def __init__(self, config: ModelConfig):
        super().__init__(vars(config))
        self.config = config
        self.model_type = config.model_type
        self.sample_rate = config.sample_rate
        self.patch_size = config.patch_size
        self.feat_dim = config.feat_dim
        self.max_length = config.max_length

    def sanitize(self, weights: dict) -> dict:
        """Map the publisher's split attention and SwiGLU projections to fused layers."""
        out = {}
        for name, value in weights.items():
            if name.startswith("feat_decoder.estimator."):
                name = name.removeprefix("feat_decoder.")
            # Keep packed weights and integer quantization scales intact.
            if mx.issubdtype(value.dtype, mx.floating):
                value = value.astype(mx.bfloat16)
            out[name] = value
        for name in list(out):
            if name.endswith(".self_attn.q_proj.weight"):
                prefix = name.removesuffix("q_proj.weight")
                out[prefix + "qkv_proj.weight"] = mx.concatenate(
                    [
                        out.pop(prefix + part + "_proj.weight")
                        for part in ("q", "k", "v")
                    ],
                    axis=0,
                )
            elif name.endswith(".mlp.gate_proj.weight"):
                prefix = name.removesuffix("gate_proj.weight")
                out[prefix + "gate_up_proj.weight"] = mx.concatenate(
                    [out.pop(name), out.pop(prefix + "up_proj.weight")], axis=0
                )
        return out

    @classmethod
    def post_load_hook(cls, model, model_path: Path, lazy: bool = False):
        model.tokenizer = CaramelTokenizer(model_path / "tokenizer.json")
        raw = mx.load(str(model_path / "voices.safetensors"))
        model._voices = {
            name: {
                key: raw[f"{name}.{key}"].astype(
                    mx.float32 if key == "vec" else mx.bfloat16
                )
                for key in ("bk", "bv", "rk", "rv", "vec")
            }
            for name in VOICES
        }
        if not lazy:
            mx.eval(model._voices)
        model.vocoder = CaramelVocoder(
            model_path / "vocoder.safetensors", model.config.vocoder_rates, lazy=lazy
        )
        return model

    @property
    def voices(self):
        return list(self._voices)

    def _flow_step(self, b):
        est = self.estimator

        def step(x, both_mu, t_emb, both_cond, w_s, dt_s):
            vel = est.velocity(x, both_mu, t_emb, both_cond)
            pos_v, neg_v = vel[:b], vel[b:]
            pf, nf = pos_v.astype(mx.float32).reshape(b, -1), neg_v.astype(
                mx.float32
            ).reshape(b, -1)
            st = mx.sum(pf * nf, axis=1, keepdims=True) / (
                mx.sum(nf * nf, axis=1, keepdims=True) + 1e-8
            )
            base = neg_v * st.reshape(b, 1, 1).astype(pos_v.dtype)
            guided = base + (w_s * (pos_v - base).astype(mx.float32)).astype(
                pos_v.dtype
            )
            return x - dt_s.astype(x.dtype) * guided

        return mx.compile(step)

    def _ar_step(self, cache_len):
        nb, nr = len(self.base_lm.layers), len(self.residual_lm.layers)

        def step(lm_h, pred_feat, pos, *caches):
            bk, bv = list(caches[:nb]), list(caches[nb : 2 * nb])
            rk, rv = list(caches[2 * nb : 2 * nb + nr]), list(caches[2 * nb + nr :])
            stop = mx.argmax(self.stop_head(nn.silu(self.stop_proj(lm_h))), axis=-1)
            emb = self.enc_to_lm_proj(self.feat_encoder(pred_feat[:, None, :, :]))
            idx = mx.arange(cache_len, dtype=mx.int32)
            mask = mx.where(
                idx <= pos,
                mx.array(0.0, dtype=mx.bfloat16),
                mx.array(-1e9, dtype=mx.bfloat16),
            )[None, None, None, :]
            nlm, nbk, nbv = self.base_lm.step(emb, bk, bv, pos, mask)
            nlm_q = self.fsq_layer(nlm)
            rin = self.fusion_concat_proj(mx.concatenate([nlm_q, emb], axis=-1))
            nres, nrk, nrv = self.residual_lm.step(rin, rk, rv, pos, mask)
            return (stop, nlm_q[:, 0, :], nres[:, 0, :], *nbk, *nbv, *nrk, *nrv)

        return mx.compile(step)

    def _prepare_prefix(self, text_ids, voice):
        v = self._voices[voice]
        ref_prefix_len = int(v["bk"].shape[3])

        prefix_len = ref_prefix_len + len(text_ids)
        cap = min(4096, 6 * (len(text_ids) - 1) + 10)
        cache_len = 512
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)
        cap = min(cap, max(1, cache_len - prefix_len - 1))
        tok_mx = mx.array([text_ids], dtype=mx.int32)
        text_emb = self.base_lm.embed_tokens(tok_mx)
        enc_out, base_kvs = self.base_lm(
            text_emb,
            causal=True,
            past_kvs=(v["bk"], v["bv"]),
            pos_offset=ref_prefix_len,
        )
        lm_h = enc_out[:, -1, :]

        res_in = self.fusion_concat_proj(
            mx.concatenate([enc_out, mx.zeros_like(enc_out)], axis=-1)
        )
        res_out, res_kvs = self.residual_lm(
            res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_prefix_len
        )
        res_h = res_out[:, -1, :]

        pad = cache_len - prefix_len
        caches = (
            *[mx.pad(kv[0], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in base_kvs],
            *[mx.pad(kv[1], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in base_kvs],
            *[mx.pad(kv[0], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in res_kvs],
            *[mx.pad(kv[1], [(0, 0), (0, 0), (0, pad), (0, 0)]) for kv in res_kvs],
        )
        prefix_cond = mx.zeros((1, self.patch_size, self.feat_dim), dtype=mx.bfloat16)
        return lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len

    def _patches(self, text_ids, voice, seed, steps, schedule, b, max_tokens):
        """Share the voice/text prefill, then advance one or more independent takes."""
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = (
            self._prepare_prefix(text_ids, voice)
        )
        if b > 1:
            lm_h = mx.repeat(lm_h, b, axis=0)
            res_h = mx.repeat(res_h, b, axis=0)
            prefix_cond = mx.repeat(prefix_cond, b, axis=0)
            caches = tuple(mx.repeat(c, b, axis=0) for c in caches)

        # Match the first draw after mx.random.seed without touching the caller's
        # RNG. Keep the native noise shape even when returning a shorter prefix.
        noise = mx.concatenate(
            [
                mx.random.normal(
                    (cap, 1, self.patch_size, self.feat_dim),
                    dtype=mx.bfloat16,
                    key=mx.random.split(mx.random.key(seed + k))[1],
                )
                for k in range(b)
            ],
            axis=1,
        )
        t_span, w_np, zero = _guidance_schedule(steps, schedule)
        dts = mx.array(t_span[:-1] - t_span[1:], dtype=mx.float32)
        ws = mx.array(w_np, dtype=mx.float32)
        t_embs = self.estimator.time_table(t_span)
        flow_step = self._flow_step(b)
        ar_step = self._ar_step(cache_len)
        mx.eval(lm_h, res_h, prefix_cond, noise, *caches)
        limit = cap if max_tokens is None else min(cap, max_tokens)
        finished = [None] * b

        for i in range(limit):
            mu = mx.concatenate(
                [self.lm_to_dit_proj(lm_h), self.res_to_dit_proj(res_h)], axis=-1
            ).reshape(b, 2, -1)
            both_mu = mx.concatenate([mu, mx.zeros_like(mu)], axis=0)
            cp = self.estimator.cond_proj(prefix_cond)
            both_cond = mx.concatenate([cp, cp], axis=0)

            x = noise[i]
            for j in range(zero, steps):
                x = flow_step(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
            pred = x

            out = ar_step(lm_h, pred, mx.array(prefix_len + i, dtype=mx.int32), *caches)
            stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
            prefix_cond = pred
            mx.eval(stop, pred, lm_h, res_h, *caches)
            count = i + 1
            if count >= 4:
                for k, flag in enumerate(stop.tolist()):
                    if flag and finished[k] is None:
                        finished[k] = count
            # As in the publisher, stop outliers once half of the takes end.
            ends = [n for n in finished if n is not None]
            cutoff = limit
            if len(ends) >= (b + 1) // 2:
                cutoff = min(limit, int(np.median(ends) * 1.35) + 4)
            final = len(ends) == b or count >= cutoff
            yield pred, finished, final
            if final:
                break

    def _decode(self, patches, voice, stream):
        if stream:
            state = {}
            pending = []
            for patch, _, final in patches:
                pending.append(patch)
                if len(pending) == 2 or final:
                    audio = self.vocoder.decode(mx.concatenate(pending, axis=1), state)
                    yield audio, len(pending), final
                    pending.clear()
            return

        batch = []
        for patch, finished, _ in patches:
            batch.append(patch)
        latents = mx.concatenate(batch, axis=1)
        if len(finished) == 1:
            yield self.vocoder.decode(latents), len(batch), True
            return
        candidates = []
        for k, end in enumerate(finished):
            take = latents[k : k + 1, : None if end is None else end * self.patch_size]
            wav = self.vocoder.decode(take)
            candidates.append(
                (np.asarray(take.astype(mx.float32)), np.asarray(wav), end is not None)
            )
        idx = _score_candidates(
            candidates, np.asarray(self._voices[voice]["vec"]), self.sample_rate
        )
        yield mx.array(candidates[idx][1]), finished[idx] or len(batch), True

    def _prepare_prompt(self, text, voice, style, max_tokens, ref_audio):
        voice = VOICES[0] if voice is None else voice
        if not text.strip():
            raise ValueError("Input text cannot be empty.")
        if voice not in self.voices:
            raise ValueError(
                f"Unknown voice {voice!r}. Choose from: {', '.join(VOICES)}"
            )
        if style not in STYLES:
            raise ValueError(
                f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}"
            )
        if max_tokens is not None and max_tokens < 1:
            raise ValueError("max_tokens must be positive.")
        if ref_audio is not None:
            raise ValueError("Caramel-2 uses preset voices, not reference audio.")
        prompt_text = f"({STYLES[style]}){text}" if STYLES[style] else text
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
        if self._voices[voice]["bk"].shape[3] + len(text_ids) >= self.max_length:
            raise ValueError("Text and voice prefix exceed Caramel's context length.")
        return voice, text_ids

    def validate_tts_request(
        self,
        *,
        input,
        voice=None,
        instruct=None,
        max_tokens=None,
        ref_audio=None,
        **kwargs,
    ) -> None:
        """Reject invalid requests before the server sends audio headers."""
        if isinstance(ref_audio, list) and not ref_audio:
            ref_audio = None
        self._prepare_prompt(input, voice, instruct or "normal", max_tokens, ref_audio)

    def generate(
        self,
        text: str,
        voice: str | None = None,
        *,
        stream: bool = False,
        seed: int = 697,
        steps: int | None = None,
        best_of: int | None = None,
        style: str = "normal",
        schedule: str = "cosine125_180",
        max_tokens: int | None = None,
        instruct: str | None = None,
        **kwargs,
    ) -> Iterator[GenerationResult]:
        """Yield unmastered mono speech. max_tokens counts acoustic patches."""
        start = time.perf_counter()
        voice, text_ids = self._prepare_prompt(
            text, voice, instruct or style, max_tokens, kwargs.get("ref_audio")
        )
        if schedule not in SCHEDULES:
            raise ValueError(
                f"Unknown schedule {schedule!r}. Choose from: {', '.join(SCHEDULES)}"
            )
        if steps is None:
            steps = 7 if stream else 16
        if best_of is None:
            best_of = 1 if stream else 4
        if steps < 2:
            raise ValueError("steps must be at least 2.")
        if not 1 <= best_of <= 4:
            raise ValueError("best_of must be between 1 and 4.")
        if stream and best_of != 1:
            raise ValueError("Streaming requires best_of=1.")
        patches = self._patches(
            text_ids, voice, seed, steps, schedule, best_of, max_tokens
        )
        prompt_tokens = len(text_ids)
        for audio, patch_count, final in self._decode(patches, voice, stream):
            mx.eval(audio)
            elapsed = time.perf_counter() - start
            samples = audio.size
            duration = samples / self.sample_rate
            hours, rem = divmod(duration, 3600)
            minutes, seconds = divmod(rem, 60)
            yield GenerationResult(
                audio=audio,
                samples=samples,
                sample_rate=self.sample_rate,
                segment_idx=0,
                token_count=patch_count,
                audio_duration=f"{int(hours):02}:{int(minutes):02}:{seconds:06.3f}",
                real_time_factor=duration / elapsed,
                prompt={
                    "tokens": prompt_tokens,
                    "tokens-per-sec": prompt_tokens / elapsed,
                },
                audio_samples={
                    "samples": samples,
                    "samples-per-sec": samples / elapsed,
                },
                processing_time_seconds=elapsed,
                peak_memory_usage=mx.get_peak_memory() / 1e9,
                is_streaming_chunk=stream,
                is_final_chunk=final,
            )
            prompt_tokens = 0
            start = time.perf_counter()
