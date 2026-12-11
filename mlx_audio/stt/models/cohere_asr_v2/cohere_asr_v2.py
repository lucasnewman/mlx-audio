# Copyright © 2026 Neywa Labs Inc.
# Adapted for MLX from Transformers' Apache-2.0 Cohere ASR v2 implementation.
import json
import math
import re
import time
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from tokenizers import Tokenizer

from mlx_audio.lm.models.cache import KVCache
from mlx_audio.stt.models.base import STTOutput
from mlx_audio.stt.models.cohere_asr.audio import CohereAudioFrontend
from mlx_audio.stt.models.cohere_asr.config import PreprocessorConfig


def _assign_timed_words(segments, timed):
    for segment in segments:
        segment["words"] = []
    for word, start, end in timed:
        segment = min(
            segments,
            key=lambda item: 0
            if item["start"] <= start < item["end"]
            else min(abs(start - item["start"]), abs(start - item["end"])),
        )
        segment["words"].append(
            {
                "word": word,
                "text": word,
                "start": round(start, 2),
                "end": round(end, 2),
            }
        )


@dataclass
class ModelConfig:
    encoder_config: dict
    decoder_config: dict
    model_type: str = "cohere_asr_v2"
    vocab_size: int = 16384
    tie_word_embeddings: bool = True
    eos_token_id: int = 3
    decoder_start_token_id: int = 13764
    word_timestamp_layer: int = None
    word_timestamp_vocab_size: int = None
    word_boundary_layer: int = None
    word_boundary_hidden_size: int = 256
    word_boundary_kernel_size: int = 5
    word_boundary_dilations: tuple = (1, 2, 4, 8)
    word_boundary_window_frames: int = 48
    word_boundary_penalty: float = 0.05
    word_boundary_min_duration_frames: int = 6

    @classmethod
    def from_dict(cls, value):
        value = dict(value)
        # Released checkpoints group the alignment settings in a sub-config.
        # Retain the flat fields when loading earlier MLX conversions.
        alignment = value.get("alignment_head_config") or {}
        for source, target in (
            ("word_timestamp_layer", "word_timestamp_layer"),
            ("vocab_size", "word_timestamp_vocab_size"),
            ("word_boundary_layer", "word_boundary_layer"),
            ("hidden_size", "word_boundary_hidden_size"),
            ("kernel_size", "word_boundary_kernel_size"),
            ("word_boundary_dilations", "word_boundary_dilations"),
            ("word_boundary_window_frames", "word_boundary_window_frames"),
            ("word_boundary_penalty", "word_boundary_penalty"),
            ("word_boundary_min_duration_frames", "word_boundary_min_duration_frames"),
        ):
            if source in alignment:
                value[target] = alignment[source]
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in value.items() if k in names})


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=c.mlp_bias)
        self.up_proj = nn.Linear(c.hidden_size, c.intermediate_size, bias=c.mlp_bias)
        self.down_proj = nn.Linear(c.intermediate_size, c.hidden_size, bias=c.mlp_bias)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    def __init__(self, c, *, encoder=False, cross=False):
        super().__init__()
        self.heads = c.num_attention_heads
        self.head_dim = getattr(c, "head_dim", c.hidden_size // self.heads)
        self.kv_heads = self.heads if encoder or cross else c.num_key_value_heads
        self.scale = self.head_dim**-0.5
        self.cross = cross
        self.q_proj = nn.Linear(
            c.hidden_size, self.heads * self.head_dim, bias=c.attention_bias
        )
        self.k_proj = nn.Linear(
            c.hidden_size, self.kv_heads * self.head_dim, bias=c.attention_bias
        )
        self.v_proj = nn.Linear(
            c.hidden_size, self.kv_heads * self.head_dim, bias=c.attention_bias
        )
        self.o_proj = nn.Linear(
            self.heads * self.head_dim, c.hidden_size, bias=encoder or c.attention_bias
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=c.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=c.rms_norm_eps)
        if not cross:
            self.rope = nn.RoPE(
                self.head_dim, traditional=False, base=c.rope_parameters["rope_theta"]
            )

    def __call__(self, x, mask=None, cache=None, memory=None):
        b, t, _ = x.shape
        q = self.q_norm(
            self.q_proj(x).reshape(b, t, self.heads, self.head_dim)
        ).transpose(0, 2, 1, 3)
        if self.cross and cache is not None and cache.get("cross") is not None:
            k, v = cache["cross"]
        else:
            source = memory if self.cross else x
            k = self.k_norm(
                self.k_proj(source).reshape(b, -1, self.kv_heads, self.head_dim)
            ).transpose(0, 2, 1, 3)
            v = (
                self.v_proj(source)
                .reshape(b, -1, self.kv_heads, self.head_dim)
                .transpose(0, 2, 1, 3)
            )
            if self.cross and cache is not None:
                cache["cross"] = (k, v)
        if not self.cross:
            kv = cache["self"] if cache is not None else None
            offset = kv.offset if kv is not None else 0
            q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
            if kv is not None:
                k, v = kv.update_and_fetch(k, v)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(y.transpose(0, 2, 1, 3).reshape(b, t, -1))


class Convolution(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, k = c.hidden_size, c.conv_kernel_size
        self.pointwise_conv1 = nn.Conv1d(d, 2 * d, 1, bias=c.convolution_bias)
        self.depthwise_conv = nn.Conv1d(
            d, d, k, padding=k // 2, groups=d, bias=c.convolution_bias
        )
        self.norm = nn.BatchNorm(d, eps=1e-5)
        self.pointwise_conv2 = nn.Conv1d(d, d, 1, bias=c.convolution_bias)

    def __call__(self, x, valid):
        a, b = mx.split(self.pointwise_conv1(x), 2, axis=-1)
        x = a * mx.sigmoid(b)
        x = x * valid[:, :, None].astype(x.dtype)
        return self.pointwise_conv2(nn.silu(self.norm(self.depthwise_conv(x))))


class Subsampler(nn.Module):
    def __init__(self, c):
        super().__init__()
        k, s, d = (
            c.subsampling_conv_kernel_size,
            c.subsampling_conv_stride,
            c.subsampling_conv_channels,
        )
        self.layers = [nn.Conv2d(1, d, k, stride=s, padding=k // 2), nn.SiLU()]
        count = int(math.log2(c.subsampling_factor))
        for _ in range(count - 1):
            self.layers.extend(
                [
                    nn.Conv2d(d, d, k, stride=s, padding=k // 2, groups=d),
                    nn.Conv2d(d, d, 1),
                    nn.SiLU(),
                ]
            )
        self.linear = nn.Linear(d * (c.num_mel_bins // s**count), c.hidden_size)

    def __call__(self, x, lengths):
        x = x * (mx.arange(x.shape[1])[None, :] < lengths[:, None])[:, :, None].astype(
            x.dtype
        )
        x = x[:, :, :, None]
        for layer in self.layers:
            x = layer(x)
            if isinstance(layer, nn.Conv2d):
                stride = layer.stride[0]
                if stride != 1:
                    lengths = (lengths - 1) // stride + 1
                valid = mx.arange(x.shape[1])[None, :] < lengths[:, None]
                x = x * valid[:, :, None, None].astype(x.dtype)
        # Match PyTorch's channel-major flattening within each time step.
        x = x.transpose(0, 1, 3, 2).reshape(x.shape[0], x.shape[1], -1)
        return self.linear(x), lengths


class EncoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.feed_forward1, self.feed_forward2 = FeedForward(c), FeedForward(c)
        self.self_attn = Attention(c, encoder=True)
        self.conv = Convolution(c)
        for name in (
            "norm_feed_forward1",
            "norm_feed_forward2",
            "norm_self_att",
            "norm_conv",
        ):
            setattr(self, name, nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps))

    def __call__(self, x, valid):
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.self_attn(self.norm_self_att(x), valid[:, None, None, :])
        x = x + self.conv(self.norm_conv(x), valid)
        return x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))


class Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.subsampler = Subsampler(c)
        self.layers = [EncoderLayer(c) for _ in range(c.num_hidden_layers)]
        self.out_norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)

    def __call__(self, features, lengths, capture=()):
        x, lengths = self.subsampler(features, lengths)
        valid = mx.arange(x.shape[1])[None, :] < lengths[:, None]
        states = {}
        for i, layer in enumerate(self.layers):
            x = layer(x, valid)
            if i in capture:
                states[i] = x
            mx.eval(x)
        return self.out_norm(x), valid, states


class DecoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn = Attention(c)
        self.encoder_attn = Attention(c, cross=True)
        self.mlp = FeedForward(c)
        for name in ("input_layernorm", "post_attention_layernorm", "final_layernorm"):
            setattr(self, name, nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps))

    def __call__(self, x, memory, mask, valid, cache):
        x = x + self.self_attn(self.input_layernorm(x), mask, cache)
        x = x + self.encoder_attn(
            self.post_attention_layernorm(x), valid[:, None, None, :], cache, memory
        )
        return x + self.mlp(self.final_layernorm(x))


class Decoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.embed_tokens = nn.Embedding(c.vocab_size, c.hidden_size)
        self.layers = [DecoderLayer(c) for _ in range(c.num_hidden_layers)]
        self.norm = nn.RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.proj = nn.Linear(c.encoder_hidden_size, c.hidden_size, bias=False)

    def __call__(self, ids, memory, valid, cache):
        x = self.embed_tokens(ids)
        mask = "causal" if ids.shape[1] > 1 else None
        for layer, state in zip(self.layers, cache):
            x = layer(x, memory, mask, valid, state)
        return self.norm(x)


class BoundaryBlock(nn.Module):
    def __init__(self, d, k, dilation):
        super().__init__()
        self.norm = nn.GroupNorm(1, d, eps=1e-5, pytorch_compatible=True)
        self.conv = nn.Conv1d(d, d, k, padding=dilation * (k // 2), dilation=dilation)
        self.pointwise_conv = nn.Conv1d(d, d, 1)

    def __call__(self, x):
        return x + self.pointwise_conv(nn.gelu(self.conv(self.norm(x))))


class WordBoundaryHead(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c.word_boundary_hidden_size
        self.encoder_projection = nn.Linear(c.encoder_config["hidden_size"], d)
        self.subframe_embeddings = mx.zeros((c.encoder_config["subsampling_factor"], d))
        self.mel_projection = nn.Conv1d(
            c.encoder_config["num_mel_bins"], d, 5, padding=2
        )
        self.blocks = [
            BoundaryBlock(d, c.word_boundary_kernel_size, rate)
            for rate in c.word_boundary_dilations
        ]
        self.classifier = nn.Conv1d(d, 2, 1)

    def __call__(self, states, features):
        x = self.encoder_projection(states)[:, :, None, :] + self.subframe_embeddings
        x = x.reshape(x.shape[0], -1, x.shape[-1])
        if x.shape[1] < features.shape[1]:
            x = mx.pad(x, ((0, 0), (0, features.shape[1] - x.shape[1]), (0, 0)))
        x = x[:, : features.shape[1]] + self.mel_projection(features)
        for block in self.blocks:
            x = block(x)
        return self.classifier(x)


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = (
            ModelConfig.from_dict(config) if isinstance(config, dict) else config
        )
        c = self.config
        self.model = {
            "encoder": Encoder(SimpleNamespace(**c.encoder_config)),
            "decoder": Decoder(SimpleNamespace(**c.decoder_config)),
        }
        if not c.tie_word_embeddings:
            self.proj_out = nn.Linear(
                c.decoder_config["hidden_size"], c.vocab_size, bias=False
            )
        if c.word_timestamp_layer is not None:
            self.word_timestamp_head = [None] * c.word_timestamp_layer + [
                nn.Conv1d(
                    c.encoder_config["hidden_size"], c.word_timestamp_vocab_size, 1
                )
            ]
        if c.word_boundary_layer is not None:
            self.word_boundary_head = WordBoundaryHead(c)
        self._frontend = CohereAudioFrontend(PreprocessorConfig())
        self._tokenizer = None
        self._alignment_tokenizer = None

    @property
    def sample_rate(self):
        return 16000

    def sanitize(self, weights):
        expected = dict(tree_flatten(self.parameters()))
        result = {}
        for key, value in weights.items():
            if (
                key.startswith("preprocessor.")
                or key.endswith("num_batches_tracked")
                or (key == "proj_out.weight" and self.config.tie_word_embeddings)
            ):
                continue
            if key.startswith("encoder."):
                key = (
                    key.replace(
                        "encoder.pre_encode.conv.", "encoder.subsampler.layers."
                    )
                    .replace("encoder.pre_encode.out.", "encoder.subsampler.linear.")
                    .replace("encoder.final_norm.", "encoder.out_norm.")
                )
                for src, dst in (
                    ("linear_q", "q_proj"),
                    ("linear_k", "k_proj"),
                    ("linear_v", "v_proj"),
                    ("linear_out", "o_proj"),
                ):
                    key = key.replace(f".self_attn.{src}.", f".self_attn.{dst}.")
                key = "model." + key.replace(".conv.batch_norm.", ".conv.norm.")
            elif key.startswith("transf_decoder._decoder."):
                key = key.replace("transf_decoder._decoder.", "model.decoder.")
                for src, dst in (
                    ("embedding.token_embedding", "embed_tokens"),
                    ("encoder_bridge", "proj"),
                    ("final_norm", "norm"),
                    ("self_norm", "input_layernorm"),
                    ("self_attention", "self_attn"),
                    ("cross_norm", "post_attention_layernorm"),
                    ("cross_attention", "encoder_attn"),
                    ("ffn_norm", "final_layernorm"),
                    ("ffn", "mlp"),
                ):
                    key = key.replace(f".{src}.", f".{dst}.")
            elif key.startswith("aux_ctc.heads."):
                key = re.sub(
                    r"aux_ctc\.heads\.(\d+)\.net\.1\.", r"word_timestamp_head.\1.", key
                )
            elif key.startswith("aux_ctc.boundary_head."):
                key = key.replace("aux_ctc.boundary_head.", "word_boundary_head.")
                for src, dst in (
                    ("enc_proj", "encoder_projection"),
                    ("mel_proj", "mel_projection"),
                    ("pw", "pointwise_conv"),
                    ("out", "classifier"),
                ):
                    key = key.replace(f".{src}.", f".{dst}.")
                if key == "word_boundary_head.sub":
                    key = "word_boundary_head.subframe_embeddings"
            if key in expected and value.shape != expected[key].shape:
                if value.ndim == 3:
                    value = value.transpose(0, 2, 1)
                elif value.ndim == 4:
                    value = value.transpose(0, 2, 3, 1)
            result[key] = (
                value.astype(mx.float32) if not self.cast_predicate(key) else value
            )
        return result

    @staticmethod
    def cast_predicate(key):
        # The reference keeps both alignment heads in float32.
        return not key.startswith(("word_boundary_head.", "word_timestamp_head."))

    @staticmethod
    def model_quant_predicate(path, module):
        return Model.cast_predicate(path + ".")

    @classmethod
    def post_load_hook(cls, model, model_path):
        model_path = Path(model_path)
        model._tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
        alignment_tokenizer_path = model_path / "alignment_tokenizer" / "tokenizer.json"
        model._alignment_tokenizer = (
            Tokenizer.from_file(str(alignment_tokenizer_path))
            if alignment_tokenizer_path.is_file()
            else None
        )
        path = Path(model_path) / "processor_config.json"
        if path.exists():
            settings = json.loads(path.read_text()).get("feature_extractor", {})
            model._frontend.config.dither = settings.get("dither", 1e-5)
        return model

    def encode(self, features, lengths, timestamps=False):
        capture = (
            (self.config.word_timestamp_layer, self.config.word_boundary_layer)
            if timestamps
            else ()
        )
        return self.model["encoder"](features, lengths, capture)

    def decode(self, ids, memory, valid, cache):
        decoder = self.model["decoder"]
        x = decoder(ids, memory, valid, cache)
        return (
            decoder.embed_tokens.as_linear(x)
            if self.config.tie_word_embeddings
            else self.proj_out(x)
        )

    def make_cache(self):
        return [
            {"self": KVCache(), "cross": None} for _ in self.model["decoder"].layers
        ]

    def prompt_tokens(self, language="en", transcript_mode="verbatim"):
        if language not in (
            "auto",
            "ar",
            "de",
            "el",
            "en",
            "es",
            "fr",
            "it",
            "ja",
            "ko",
            "nl",
            "pl",
            "pt",
            "vi",
            "zh",
        ):
            raise ValueError(f"Unsupported language: {language}")
        if transcript_mode not in ("verbatim", "clean"):
            raise ValueError("transcript_mode must be verbatim or clean")
        language = "unklang" if language == "auto" else language
        prompt = f"<|startofcontext|><|startoftranscript|><|pnc|><|{transcript_mode}|><|{language}|>"
        return [self.config.decoder_start_token_id] + self._tokenizer.encode(
            prompt, add_special_tokens=False
        ).ids

    def generate(
        self,
        audio,
        *,
        language="en",
        transcript_mode="verbatim",
        max_tokens=1024,
        sample_rate=None,
        word_timestamps=False,
        verbose=False,
        **kwargs,
    ):
        from mlx_audio.stt.utils import load_audio, resample_audio

        if word_timestamps and (
            self.config.word_timestamp_layer is None
            or self.config.word_boundary_layer is None
        ):
            raise ValueError("This checkpoint does not contain word timestamp heads")
        if word_timestamps and self._alignment_tokenizer is None:
            raise ValueError(
                "Word timestamps require alignment_tokenizer/tokenizer.json from the checkpoint"
            )
        if word_timestamps:
            blank_id = self._alignment_tokenizer.token_to_id("▁")
            if blank_id is None or blank_id + 1 != self.config.word_timestamp_vocab_size:
                raise ValueError(
                    "Alignment tokenizer blank ID does not match the word timestamp head vocabulary"
                )
        started = time.perf_counter()
        if isinstance(audio, (str, Path)):
            waveform = load_audio(str(audio), sr=self.sample_rate)
        else:
            waveform = mx.array(audio, dtype=mx.float32)
            waveform = self._frontend._normalize_waveform(waveform)
            if sample_rate and sample_rate != self.sample_rate:
                waveform = mx.array(
                    resample_audio(np.array(waveform), sample_rate, self.sample_rate)
                )
        if waveform.size == 0:
            return STTOutput(text="", segments=[], language=language)
        prompt = self.prompt_tokens(language or "auto", transcript_mode)
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        budget = min(
            max_tokens,
            self.config.decoder_config.get("max_position_embeddings", 4096)
            - len(prompt),
        )
        # Use the same quiet-boundary splitting as the reference frontend.
        chunk_size, search_size, window = (
            35 * self.sample_rate,
            5 * self.sample_rate,
            1600,
        )
        segments, generated, position = [], 0, 0
        timestamp_chunks: list[dict] = []
        if word_timestamps:
            from .alignment import (
                QUIET_EDGE_MIN_DURATION,
                _detect_quiet_spans,
                _frame_rms,
            )
        while position < len(waveform):
            end = min(position + chunk_size, len(waveform))
            if end < len(waveform):
                start = end - search_size
                candidates = range(start, end - window, window)
                end = min(
                    candidates,
                    key=lambda i: float(mx.mean(waveform[i : i + window] ** 2).item()),
                )
            features, lengths = self._frontend([waveform[position:end]])
            dtype = self.model["encoder"].subsampler.layers[0].weight.dtype
            features = features.astype(dtype)
            encoded, valid, states = self.encode(
                features, lengths, timestamps=word_timestamps
            )
            memory = self.model["decoder"].proj(encoded)
            cache, ids, tokens = self.make_cache(), mx.array([prompt]), []
            for _ in range(budget):
                logits = self.decode(ids, memory, valid, cache)
                next_token = mx.argmax(logits[:, -1], axis=-1)
                token = int(next_token.item())
                if token == self.config.eos_token_id:
                    break
                tokens.append(token)
                ids = next_token[:, None]
            text = self._tokenizer.decode(tokens, skip_special_tokens=True).strip()
            segment = {
                "start": position / self.sample_rate,
                "end": end / self.sample_rate,
                "text": text,
            }
            if word_timestamps:
                # The reference aligns all chunks' logits in one cross-chunk pass
                # (per-chunk independent alignment is what glitched at chunk
                # boundaries and long silences), so the loop only collects.
                c = self.config
                length = int(lengths[0].item())
                ctc = self.word_timestamp_head[c.word_timestamp_layer](
                    states[c.word_timestamp_layer].astype(mx.float32)
                )
                boundary = self.word_boundary_head(
                    states[c.word_boundary_layer][
                        :, : -(-length // c.encoder_config["subsampling_factor"])
                    ].astype(mx.float32),
                    features[:, :length].astype(mx.float32),
                )
                timestamp_chunks.append({
                    "ctc": np.array(ctc[0], dtype=np.float32),
                    "boundary": np.array(boundary[0], dtype=np.float32),
                    "length": length,
                    "offset": position / self.sample_rate,
                    "text": text,
                    "silence_spans": _detect_quiet_spans(
                        np.array(waveform[position:end]), self.sample_rate
                    ),
                    "edge_silence_spans": _detect_quiet_spans(
                        np.array(waveform[position:end]),
                        self.sample_rate,
                        min_duration=QUIET_EDGE_MIN_DURATION,
                    ),
                    "frame_rms": _frame_rms(
                        np.array(waveform[position:end]), self.sample_rate
                    ),
                })
            segments.append(segment)
            generated += len(tokens)
            if verbose:
                print(text, flush=True)
            position = end
        from .alignment import (
            ReferenceAligner,
            WordAligner,
            _is_chinese_or_japanese_script,
        )

        unaligned_words, alignment_error = None, None
        if word_timestamps and timestamp_chunks:
            no_space_a = language in ("ja", "zh") or (
                language in (None, "auto")
                and _is_chinese_or_japanese_script(
                    "".join(c["text"] for c in timestamp_chunks))
            )
            joined = ("" if no_space_a else " ").join(
                c["text"] for c in timestamp_chunks if c["text"].strip())
            alignment_language = language
            if language in (None, "auto") and _is_chinese_or_japanese_script(joined):
                alignment_language = "zh"
            # logits memory of the cross-chunk pass: head frames x vocab x 4B;
            # above the cap fall back to the legacy per-chunk path
            subsampling_factor = self.config.encoder_config.get("subsampling_factor", 8)
            head_bytes = (
                sum(-(-c["length"] // subsampling_factor) for c in timestamp_chunks)
                * (self.config.word_timestamp_vocab_size + 1)
                * 4
            )
            if head_bytes <= 4 * 1024 ** 3:
                aligner = ReferenceAligner(
                    self._tokenizer,
                    window=self.config.word_boundary_window_frames,
                    penalty=self.config.word_boundary_penalty,
                    min_duration=self.config.word_boundary_min_duration_frames,
                    subsampling_factor=subsampling_factor,
                    alignment_tokenizer=self._alignment_tokenizer,
                    hop_duration=(
                        self._frontend.config.hop_length
                        / self._frontend.config.sample_rate
                    ),
                )
                timed, unaligned_words, alignment_error = aligner.align_across(
                    joined, alignment_language, timestamp_chunks)
                _assign_timed_words(segments, timed)
                if unaligned_words:
                    import logging
                    logging.getLogger(__name__).warning(
                        "cohere asr: %d unaligned words (%s)",
                        len(unaligned_words), alignment_error)
            else:
                import logging
                logging.getLogger(__name__).warning(
                    "cohere asr: alignment logits too large (%.1f GiB), falling back "
                    "to per-chunk alignment", head_bytes / 1024 ** 3)
                legacy = WordAligner(
                    self._tokenizer,
                    subsampling_factor=subsampling_factor,
                    hop_duration=(
                        self._frontend.config.hop_length
                        / self._frontend.config.sample_rate
                    ),
                    window=self.config.word_boundary_window_frames,
                    penalty=self.config.word_boundary_penalty,
                    min_duration=self.config.word_boundary_min_duration_frames,
                    alignment_tokenizer=self._alignment_tokenizer,
                )
                for segment, chunk in zip(segments, timestamp_chunks):
                    segment["words"] = legacy.align(
                        chunk["text"], alignment_language, chunk["ctc"],
                        chunk["boundary"], chunk["length"], chunk["offset"])

        no_space = language in ("ja", "zh") or (
            language in (None, "auto")
            and _is_chinese_or_japanese_script("".join(s["text"] for s in segments))
        )
        separator = "" if no_space else " "
        elapsed = time.perf_counter() - started
        count = len(prompt) * len(segments)
        return STTOutput(
            text=separator.join(s["text"] for s in segments),
            segments=segments,
            language=language,
            prompt_tokens=count,
            generation_tokens=generated,
            total_tokens=count + generated,
            total_time=elapsed,
            unaligned_words=unaligned_words,
            alignment_error=alignment_error,
        )
