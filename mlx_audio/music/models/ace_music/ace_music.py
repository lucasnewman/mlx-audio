# Copyright © 2026 Neywa Labs Inc.

"""The looped LM → music tokens → DiT → audio decoder pipeline."""

from __future__ import annotations

import json
import warnings
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_audio.tts.models.base import GenerationResult

from . import prompting
from .config import GenerationRequest, ModelConfig
from .timeline import SAMPLE_RATE, Timeline


def load_runtime_weights(model_path):
    """The shared loader handles LM weights; the post-load hook loads audio components."""
    return mx.load(str(Path(model_path) / "lm/model.safetensors"))


class Model(nn.Module):
    model_type = "ace_music"
    sample_rate = SAMPLE_RATE

    def __init__(self, config: ModelConfig):
        super().__init__()
        from .language import Model as LanguageModel
        from .language import ModelArgs

        self.config = config
        self.path, self.bits = Path(config.model_path), config.weight_bits
        lm_config = json.loads((self.path / "lm/config.json").read_text())
        args = ModelArgs.from_dict(
            {
                **lm_config,
                "checkpoint": str(self.path / "lm"),
                "loop_depth": config.loop_depth,
            }
        )
        self.language_model = LanguageModel(args)

    def sanitize(self, weights):
        return {
            "language_model." + key: value
            for key, value in self.language_model.sanitize(weights).items()
        }

    @staticmethod
    def post_load_hook(model, model_path):
        from transformers import AutoTokenizer

        from .audio_decoder import AceMusicFlashAudioDecoder
        from .dit import AceMusicFlashDiT

        # Quantize physical layers once, before the loop creates shared logical visits.
        if model.bits != 16:
            nn.quantize(model.language_model, group_size=64, bits=model.bits)
        mx.eval(model.language_model.parameters())
        model.language_model._expand()
        model.language_model.eval()
        model.tokenizer = AutoTokenizer.from_pretrained(
            model_path / "lm", local_files_only=True
        )
        model.first, model.last = prompting.validate_music_tokenizer(model.tokenizer)
        model.stops = prompting.stop_token_ids(model.tokenizer)
        model.think_stops = prompting.cot_stop_token_ids(model.tokenizer)
        model.dit = AceMusicFlashDiT(model_path / "dit", text_bits=model.bits)
        model.decoder = AceMusicFlashAudioDecoder(model_path / "decoder")
        mx.clear_cache()
        return model

    def generate(
        self,
        text: str,
        *,
        lyrics: str = "",
        duration: float = 30.0,
        steps: int = 15,
        seed: int = 0,
        cfg_scale: float = 1.0,
        generate_score: bool = False,
        score: str | None = None,
        language: str | None = None,
        progress_callback=None,
        negative_prompt: str | None = None,
        **kwargs,
    ):
        """Yield contiguous 48 kHz stereo chunks through the standard audio interface."""
        if negative_prompt:
            raise ValueError("ACE Music does not support a negative prompt")
        request = GenerationRequest(
            prompt=text,
            lyrics=lyrics,
            duration=duration,
            steps=steps,
            seed=seed,
            guidance=cfg_scale,
            generate_score=generate_score,
            score=score,
            language=language,
            progress_callback=progress_callback,
        )
        started = perf_counter()
        iterator = self._stream_generate(request)
        expected_start = 0
        try:
            for index, (audio, start, metadata, final) in enumerate(iterator):
                if start != expected_start:
                    raise RuntimeError(
                        "Music stream returned a gap or duplicate samples"
                    )
                samples = audio.shape[0]
                expected_start += samples
                elapsed = perf_counter() - started
                seconds = samples / self.sample_rate
                yield GenerationResult(
                    audio=audio,
                    samples=samples,
                    sample_rate=self.sample_rate,
                    segment_idx=index,
                    token_count=samples // (self.sample_rate // 25),
                    audio_duration=f"{int(seconds // 3600):02d}:{int(seconds % 3600 // 60):02d}:{seconds % 60:06.3f}",
                    real_time_factor=elapsed / (expected_start / self.sample_rate),
                    prompt=deepcopy(metadata),
                    audio_samples={"samples": samples, "start_sample": start},
                    processing_time_seconds=elapsed,
                    peak_memory_usage=mx.get_peak_memory() / 1e9,
                    is_streaming_chunk=True,
                    is_final_chunk=final,
                )
        finally:
            iterator.close()

    def _sample(self, text, stage, *, seed, limit, progress=None):
        from mlx_audio.lm.generate import generate_step

        from .sampling import make_logits_processor, make_sampler

        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) + limit > 24576:
            raise ValueError(
                "The prompt and requested generation exceed the 24576-token loop context"
            )
        model = self.language_model
        if stage == "music":
            model.set_head(
                allow=list(range(self.first, self.last + 1)) + sorted(self.stops)
            )
            temperature, top_k, top_p, penalty, window = 1.0, 100, 0.95, 1.2, 50
        elif stage == "abc":
            model.set_head(
                block=(
                    int(self.tokenizer.convert_tokens_to_ids("<|endoftext|>")),
                    self.last,
                )
            )
            temperature, top_k, top_p, penalty, window = 0.7, 30, 0.9, 1.005, 100
        else:
            model.set_head(block=(self.first, self.last))
            temperature, top_k, top_p, penalty, window = 1.0, 30, 0.9, 1.0, 0
        processors = [make_logits_processor(len(ids), penalty, window)]
        iterator = generate_step(
            mx.array(ids),
            model,
            max_tokens=limit,
            sampler=make_sampler(temperature, top_k, top_p, seed=seed),
            logits_processors=processors,
        )
        seen = []
        try:
            for index, (token, _) in enumerate(iterator):
                if progress and (index % 25 == 0 or index + 1 == limit):
                    progress(stage, index + 1, limit)
                if token in self.stops:
                    break
                seen.append(token)
                yield token
                if stage == "plan" and token in self.think_stops:
                    break
                if stage == "abc" and "</abc>" in self.tokenizer.decode(seen):
                    break
        finally:
            iterator.close()
            model.set_head()

    def _plan(self, request):
        user = prompting.prepare_user_prompt(request.prompt, request.lyrics)
        score = request.score.strip() if request.score else None
        fields = prompting.score_fields(score) if score else {}
        use_score = request.generate_score or bool(score)
        user += "\n\n# Reference\nnone\nuse_abc: "
        chat = prompting.build_chat_prompt(user + str(use_score).lower())
        for attempt in range(5):
            ids = list(
                self._sample(
                    chat,
                    "plan",
                    seed=prompting.cot_retry_seed(request.seed, attempt),
                    limit=1024,
                    progress=request.progress_callback,
                )
            )
            plan, complete = prompting.extract_cot(
                self.tokenizer.decode(ids, skip_special_tokens=False)
            )
            try:
                if not complete:
                    raise ValueError("The language model did not close the plan")
                plan = prompting.replace_cot_duration(
                    plan, request.duration, units_per_second=1
                )
                for key, value in fields.items():
                    plan = prompting.replace_cot_field(plan, key, value)
                meta = prompting.parse_cot_metadata(plan)
                break
            except (TypeError, ValueError):
                if attempt == 4:
                    raise
        if request.generate_score and not score:
            ids = list(
                self._sample(
                    chat + plan + "\n<abc>\n",
                    "abc",
                    seed=request.seed,
                    limit=8192,
                    progress=request.progress_callback,
                )
            )
            generated = self.tokenizer.decode(ids, skip_special_tokens=False)
            score, closed, _ = generated.partition("</abc>")
            if not closed:
                score = prompting.completed_abc_prefix(score)
                warnings.warn(
                    (
                        "Incomplete ABC score. Keeping complete bars."
                        if score
                        else "No complete ABC bars. Continuing without a score."
                    ),
                    RuntimeWarning,
                    stacklevel=2,
                )
            score = score.rstrip() or None
            if not score:
                chat = prompting.build_chat_prompt(user + "false")
        suffix = f"\n<abc>\n{score}\n</abc>\n\n" if score else "\n\n"
        condition = {
            "caption": meta.get("caption") or request.prompt,
            "lyrics": request.lyrics or "[Instrumental]",
            "duration_seconds": request.duration,
            "bpm": meta.get("bpm"),
            "timesignature": meta.get("timesignature"),
            "keyscale": meta.get("keyscale"),
            "vocal_language": request.language or meta.get("language"),
        }
        return (
            chat + plan + suffix,
            condition,
            {"plan": plan, "score": score, "condition": condition},
        )

    def _stream_generate(self, request):
        started = perf_counter()
        prefix, condition, metadata = self._plan(request)
        codes, timeline = [], Timeline()
        metadata.update(
            text=request.prompt,
            lyrics=request.lyrics,
            seed=request.seed,
            music_tokens=codes,
            weight_bits=self.bits,
        )
        limit = prompting.code_generation_budget(request.duration)

        def render(closed):
            while (window := timeline.next_window(len(codes), closed)) is not None:
                if request.progress_callback:
                    request.progress_callback("denoise", window.start, limit)
                latent, _ = self.dit.generate(
                    codes[window.start : window.end],
                    condition,
                    mx.array(timeline.reference(window)),
                    seed=(request.seed + window.start) % 2**32,
                    redo=window.redo,
                    steps=request.steps,
                    scale=request.guidance,
                )
                if request.progress_callback:
                    request.progress_callback("decode", window.end, limit)
                pcm = self.decoder.decode(latent)
                begin, audio = timeline.accept(
                    window, np.asarray(latent), np.asarray(pcm)
                )
                if len(audio):
                    metadata["seconds"] = perf_counter() - started
                    yield mx.array(audio), begin, metadata, window.final

        iterator = self._sample(
            prefix,
            "music",
            seed=request.seed + 1,
            limit=limit,
            progress=request.progress_callback,
        )
        try:
            for token in iterator:
                if not self.first <= token <= self.last:
                    raise RuntimeError(f"Unexpected token in the music stage: {token}")
                codes.append(token - self.first)
                yield from render(False)
        finally:
            iterator.close()
        if len(codes) < 2:
            raise RuntimeError(
                "The language model generated fewer than two music tokens"
            )
        yield from render(True)
        begin, audio = timeline.finish()
        if len(audio):
            metadata["seconds"] = perf_counter() - started
            yield mx.array(audio), begin, metadata, True
