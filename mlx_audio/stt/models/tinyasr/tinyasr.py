"""Speech recognition with Telegram's quantized TinyASR packs."""

import time
from itertools import islice
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from huggingface_hub import hf_hub_download

from mlx_audio.stt.models.base import STTOutput
from mlx_audio.stt.models.cohere_asr.cohere_asr import split_audio_chunks_energy
from mlx_audio.stt.utils import TINYASR_REPO, load_audio

from .decoder import Decoder, GreedyDecoder, Joiner, beam_search
from .encoder import Subsampling, Zipformer, features
from .pack import PACKS, ModelConfig, pack_for_language, read_pack
from .session import StreamingSession
from .zapformer import Zapformer


def timed_words(tokens, config, lang, start, end):
    """Group transducer emissions into words, compensating for the 320 ms lag."""
    words = []
    for token, frame in tokens:
        piece = config.piece(token, lang)
        if not piece:
            continue
        new_word = piece.startswith("▁")
        piece = piece.lstrip("▁")
        t = start + (frame - 8) * 0.04
        if new_word or not words:
            previous = words[-1]["end"] if words else start
            t0 = min(end, max(previous, t))
            if words and t0 - previous <= 0.12:
                words[-1]["end"] = t0
            words.append({"word": "", "start": t0, "end": min(t0 + 0.04, end)})
        word = words[-1]
        word["word"] += piece
        if any(c.isalnum() for c in piece):
            word["end"] = max(word["end"], min(t + 0.04, end))
    return [w for w in words if w["word"]]


class Model(nn.Module):
    sample_rate = 16000

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.language = config.languages[0]
        self._source = None
        self.encoder_embed = Subsampling(config)
        self.encoder = Zapformer(config) if config.zapformer else Zipformer(config)
        self.lang_embed = nn.Embedding(len(config.languages), config.stacks[0].dim)
        self.lang_dec = (
            nn.Embedding(len(config.languages), 512) if config.lang_dec else None
        )
        self.decoder = Decoder(config)
        self.joiner = Joiner(config)

    def sanitize(self, weights):
        out = {}
        conv_indices = (0, 3, 5) if self.config.zapformer else (0, 4, 7)
        for key, value in weights.items():
            # EOU is a separate classifier. The extra per-layer bypass_scale
            # parameter is unused by both Zipformer2 bypass modules.
            if key.startswith("eou_head.") or (
                key.endswith(".bypass_scale") and key.split(".")[-2].isdigit()
            ):
                continue
            key = key.replace(".encoder.layers.", ".layers.")
            if key.startswith("encoder_embed.conv."):
                _, _, index, name = key.split(".")
                key = f"encoder_embed.conv.{conv_indices.index(int(index))}.{name}"
            if key.startswith(("lang_embed.", "lang_dec.")):
                value = value[: len(self.config.languages)]
            if key.endswith(".rel_pos.weight"):
                value = value.flatten(0, 1)
            elif key.endswith(".weight") and value.ndim in (3, 4):
                value = mx.moveaxis(value, 1, -1)
            if key.startswith("decoder.lstm."):
                continue
            key = key.replace("decoder.lstm_gate_m.g", "decoder.lstm_gate")
            key = key.replace("decoder.conv2_gate.g", "decoder.conv2_gate")
            out[key] = value
        if self.config.lstm:
            out["decoder.lstm.Wx"] = weights["decoder.lstm.weight_ih_l0"]
            out["decoder.lstm.Wh"] = weights["decoder.lstm.weight_hh_l0"]
            out["decoder.lstm.bias"] = (
                weights["decoder.lstm.bias_ih_l0"] + weights["decoder.lstm.bias_hh_l0"]
            )
        return out

    def __call__(self, fbank, lang=0):
        x = self.encoder_embed(fbank)
        return self.encoder(x + self.lang_embed(mx.array([lang])))

    def language_vector(self, lang):
        return self.lang_dec(mx.array([lang])) if self.lang_dec is not None else 0

    def decode(self, encoded, lang, max_tokens=8192, beam_size=1):
        if beam_size == 1:
            steps = GreedyDecoder(self, lang).steps(encoded)
            return list(islice((pair for pair in steps if pair[0]), max_tokens))
        return beam_search(
            self.decoder,
            self.joiner,
            self.joiner.encoder_proj(encoded),
            mx.array(self.config.token_ids(lang)),
            self.language_vector(lang),
            max_tokens,
            beam_size,
        )

    def _for_language(self, language):
        language = language or self.language
        try:
            return self, self.config.language_id(language)
        except ValueError:
            if self._source is None:
                raise
        # The server may receive a language after loading the default model.
        # Keep that model intact when the request needs a different pack.
        source, revision = self._source
        model = load_pack(source, language=language, revision=revision)
        return model, model.config.language_id(language)

    def create_streaming_session(self, *, language=None, temperature=0.0):
        if temperature:
            raise ValueError("TinyASR live transcription uses greedy decoding")
        return StreamingSession(*self._for_language(language))

    def generate(
        self,
        audio,
        language=None,
        *,
        beam_size=4,
        chunk_duration=30.0,
        max_tokens=8192,
        stream=False,
        verbose=False,
    ):
        """Transcribe a file or a mono 16 kHz waveform. Streaming yields text deltas."""
        if beam_size < 1 or max_tokens < 1 or chunk_duration < 1:
            raise ValueError(
                "beam_size, max_tokens and chunk_duration must be at least 1"
            )
        model, lang = self._for_language(language)
        begin = time.perf_counter()
        if isinstance(audio, (str, Path)):
            audio = load_audio(str(audio), sr=self.sample_rate)
        else:
            audio = mx.array(audio, dtype=mx.float32)
        if audio.ndim != 1:
            raise ValueError("TinyASR expects a mono waveform sampled at 16000 Hz")
        if stream:
            return StreamingSession(model, lang).transcribe(audio, max_tokens)
        return model._transcribe(
            audio, lang, beam_size, max_tokens, chunk_duration, begin
        )

    def _transcribe(self, audio, lang, beam_size, max_tokens, chunk_duration, begin):
        segments = []
        frames = count = 0
        chunks = split_audio_chunks_energy(
            audio, self.sample_rate, chunk_duration, min(3, chunk_duration / 4), 1600
        )
        for a, b in chunks:
            if count >= max_tokens:
                break
            if (b - a + 80) // 160 < 16 or not mx.any(audio[a:b]).item():
                continue
            encoded = self(features(audio[a:b]), lang)
            tokens = self.decode(encoded, lang, max_tokens - count, beam_size)
            count += len(tokens)
            frames += encoded.shape[0]
            words = timed_words(
                tokens, self.config, lang, a / self.sample_rate, b / self.sample_rate
            )
            if words:
                segments.append(
                    {
                        "text": " ".join(w["word"] for w in words),
                        "start": words[0]["start"],
                        "end": words[-1]["end"],
                        "words": words,
                    }
                )
        elapsed = time.perf_counter() - begin
        tag = self.config.languages[lang]
        separator = (
            ""
            if tag.split("-")[0] in {"zh", "ja", "yue", "km", "th", "lo", "my"}
            else " "
        )
        return STTOutput(
            text=separator.join(s["text"] for s in segments),
            segments=segments,
            language=tag,
            prompt_tokens=frames,
            generation_tokens=count,
            total_tokens=frames + count,
            total_time=elapsed,
            prompt_tps=frames / elapsed,
            generation_tps=count / elapsed,
        )


def load_pack(
    source, *, language=None, pack=None, revision=None, force_download=False, lazy=False
):
    path = Path(source).expanduser()
    collection = None
    if str(source).lower() == TINYASR_REPO.lower():
        if pack is None:
            collection = (TINYASR_REPO, revision)
            pack = pack_for_language(language or "en")
        if pack not in PACKS:
            raise ValueError(f"Unknown TinyASR pack {pack!r}")
        path = Path(
            hf_hub_download(
                TINYASR_REPO,
                f"models/{pack}.tzf.gz",
                revision=revision,
                force_download=force_download,
            )
        )
    elif pack is not None:
        raise ValueError("Pass pack only with the TinyASR repository ID")
    config, weights = read_pack(path)
    lang = config.language_id(language)
    model = Model(config)
    model.language = config.languages[lang]
    model._source = collection
    weights = model.sanitize(weights)

    def quantization(path, module):
        if path + ".scales" not in weights:
            return False
        bits = weights[path + ".weight"].shape[1] * 32 // module.weight.shape[1]
        return {"bits": bits, "group_size": 64}

    nn.quantize(model, class_predicate=quantization)
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    if not lazy:
        mx.eval(model.parameters())
    return model
