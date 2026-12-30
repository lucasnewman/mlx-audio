"""Native MLX inference for inclusionAI/LLaDA3.0-Live."""

import json
from pathlib import Path

import mlx.core as mx
from mlx import nn
from tokenizers import Tokenizer

from mlx_audio.lm.models.bailing_moe_v3 import sanitize_backbone
from mlx_audio.resample import sinc_resample
from mlx_audio.sts.models.base import STSOutput
from mlx_audio.tts.models.qwen3_tts.config import Qwen3TTSTokenizerDecoderConfig
from mlx_audio.tts.models.qwen3_tts.speech_tokenizer import (
    Qwen3TTSSpeechTokenizer,
    Qwen3TTSSpeechTokenizerDecoder,
)
from mlx_audio.utils import load_audio

from .config import ModelConfig
from .session import CHUNK_SAMPLES, DuplexSession
from .talker import Feedback, SpeechStream, Talker, TemporalMTP, language_name


class Model(nn.Module):
    model_type = "llada3_live"
    sample_rate = 24000

    def __init__(self, config):
        super().__init__()
        self.config = config = (
            ModelConfig.from_dict(config) if isinstance(config, dict) else config
        )
        if config.thinker:
            from .thinker import Thinker

            self.thinker = Thinker(config.thinker)
        if config.talker:
            cfg = config.talker
            self.talker = Talker(cfg)
            self.mtp = TemporalMTP(cfg["mtp_config"])
            self.feedback = Feedback(cfg)
            self.speech_decoder = Qwen3TTSSpeechTokenizerDecoder(
                Qwen3TTSTokenizerDecoderConfig(**cfg["decoder_config"])
            )
        if not (config.thinker or config.talker):
            raise ValueError("Missing LLaDA3-Live component configuration")

    @staticmethod
    def model_quant_predicate(path, module):
        return path.startswith("thinker.language_model.") and not path.endswith(
            ".mlp.gate"
        )

    @staticmethod
    def cast_predicate(key):
        return not key.startswith("speech_decoder.") and not key.endswith(
            (".A_log", ".dt_bias", ".expert_bias", "_conv1d_right.weight")
        )

    def sanitize(self, weights):
        weights = dict(weights)
        if self.config.thinker:
            for key, value in weights.items():
                if (
                    key.startswith("thinker.audio_encoder.conv")
                    and value.ndim == 4
                    and value.shape[-2:] == (3, 3)
                ):
                    weights[key] = value.transpose(0, 2, 3, 1)
                elif key.endswith("_conv1d_right.weight") and value.shape[1] == 1:
                    weights[key] = value.transpose(0, 2, 1)
            weights = sanitize_backbone(
                weights,
                self.thinker.language_model.args,
                "thinker.language_model.model.",
            )
        codec_key = "talker.model.codec_embedding.weight"
        if codec_key in weights:
            weights["talker.model.embed_tokens.weight"] = weights.pop(codec_key)
            decoder = {
                k: weights.pop(k)
                for k in list(weights)
                if k.startswith("speech_decoder.")
            }
            weights.update(Qwen3TTSSpeechTokenizer.sanitize(decoder))
        return weights

    @staticmethod
    def post_load_hook(model, model_path):
        root = Path(model_path)
        paired = model.config.thinker and model.config.talker
        if model.config.thinker:
            path = root / "thinker" if paired else root
            model.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        if model.config.talker:
            path = root / "talker" if paired else root
            model.talker_tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        if paired:
            mapping = json.loads((root / "router/mapping.json").read_text())
            model._router = mapping["qwen_ids_by_live_id"]
        return model

    def stream_audio(self, text, *, language="auto", **kwargs):
        """Synthesize text, yielding mono 80 ms MLX arrays at 24 kHz."""
        if not self.config.talker:
            raise ValueError("Speech synthesis requires the Talker")
        if not text or not text.strip():
            raise ValueError("Expected nonempty text")
        text = text.strip().replace("#3", "，").replace("#4", "。")
        ids = self.talker_tokenizer.encode(text, add_special_tokens=False).ids
        speech = SpeechStream(self, language_name(language, text), **kwargs)
        speech.push(ids, final=True)
        while not speech.done:
            frame = speech.next_frame()
            if frame is not None:
                yield frame

    def new_duplex_session(self, **kwargs):
        return DuplexSession(self, **kwargs)

    def generate(
        self,
        audio=None,
        *,
        text=None,
        language="auto",
        sample_rate=16000,
        tail_chunks=80,
        text_only=False,
        system_prompt=None,
        mode="ar",
        **kwargs,
    ):
        """Replay a recorded question until its first reply, or synthesize text."""
        if text is not None:
            if audio is not None or text_only:
                raise ValueError("Text synthesis expects text alone")
            frames = list(self.stream_audio(text, language=language, **kwargs))
            return STSOutput(audio=mx.concatenate(frames), sample_rate=self.sample_rate)
        if audio is None or tail_chunks < 0:
            raise ValueError("Provide audio and a non-negative tail_chunks")
        if isinstance(audio, (str, Path)):
            wave = load_audio(str(audio), sample_rate=16000)
        else:
            wave = mx.array(audio, dtype=mx.float32)
            if wave.ndim != 1 or sample_rate <= 0:
                raise ValueError("Expected mono audio and a positive sample rate")
            wave = sinc_resample(wave, sample_rate, 16000)
        if not wave.size:
            raise ValueError("Empty input audio")
        wave = mx.pad(
            wave, (0, -wave.size % CHUNK_SAMPLES + tail_chunks * CHUNK_SAMPLES)
        )
        frames, ids = [], []
        with self.new_duplex_session(
            language=language,
            system_prompt=system_prompt,
            text_only=text_only,
            mode=mode,
            **kwargs,
        ) as session:
            for chunk in wave.reshape(-1, CHUNK_SAMPLES):
                event = session.step(chunk)
                if event["protocol_errors"]:
                    raise ValueError(event["protocol_errors"])
                if event["audio"] is not None:
                    frames.append(event["audio"])
                ids.extend(event["text_token_ids"])
                if ids and (event["turn_eos"] or event["state"] == "listen"):
                    tail = session.read_audio()
                    if tail is not None:
                        frames.append(tail)
                    break
            else:
                raise ValueError(
                    "No complete spoken reply. Check audio or increase tail_chunks"
                )
            return STSOutput(
                audio=mx.concatenate(frames) if frames else None,
                sample_rate=self.sample_rate,
                text=session.protocol.decode(ids),
            )
