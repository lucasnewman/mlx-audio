import logging
import math
from typing import ClassVar, NamedTuple

import mlx.core as mx
import mlx.nn as nn

from .utils import download_if_necessary

logger = logging.getLogger(__name__)


class TokenizedText(NamedTuple):
    tokens: mx.array


class CategoricalConditioner(nn.Module):
    def __init__(self, n_bins: int, dim: int, output_dim: int):
        super().__init__()
        self.embed = nn.Embedding(n_bins + 1, dim)
        self.output_proj = nn.Linear(dim, output_dim, bias=False)

    def __call__(self, tokens: mx.array) -> mx.array:
        return self.output_proj(self.embed(tokens))


class VoiceNameConditioner(CategoricalConditioner):
    # Gradium's 4.5M model card names the voices by catalog ID. The config
    # appends an embedding revision and defines the actual row order.
    _NAMES: ClassVar[dict[str, str]] = {
        "4rdlkbxRv4m3UQTW": "Tilly",
        "CF0NgaMwHMMrHZn0": "Reuben",
        "6MFfc37kq0sBjBjy": "Sterling",
        "_6Aslh2DxfmnRLmP": "Russell",
        "dME3IWyZBvmh1n1q": "Toby",
        "4SZHfMpw-p46Ywgs": "Harper",
        "Bla6SbVMczYnOhfK": "Marlowe",
        "D6COLz20Hw7uh3UK": "Brooklyn",
        "GgfEkEJtxZR7gnpy": "Freya",
    }

    def __init__(self, lut: dict, output_dim: int):
        super().__init__(lut["n_bins"], lut["dim"], output_dim)
        values = lut.get("possible_values")
        if not values or len(values) > lut["n_bins"]:
            raise ValueError("Invalid voice_name lookup table.")
        default = lut.get("default_value")
        self.names = []
        self._indices = {"default": values.index(default) if default in values else 0}
        for index, value in enumerate(values):
            voice_id = value.split(".", 1)[0]
            name = self._NAMES.get(voice_id, value)
            self.names.append(name)
            for key in (value, voice_id, name):
                self._indices[key.lower()] = index

    def index_for_voice(self, voice: str | None) -> int:
        if voice is None:
            voice = "default"
        if not isinstance(voice, str) or voice.lower() not in self._indices:
            raise ValueError(
                f"Choose one of the built-in voices: {', '.join(self.names)}"
            )
        return self._indices[voice.lower()]

    def for_voice(self, voice: str | None) -> mx.array:
        return self(mx.array([self.index_for_voice(voice)], dtype=mx.int32))


class ContinuousConditioner(nn.Module):
    def __init__(
        self,
        dim: int,
        output_dim: int,
        scale_factor: float,
        max_period: float = 10000.0,
    ):
        super().__init__()
        if dim < 4 or dim % 2:
            raise ValueError("Continuous conditioning requires an even dim >= 4.")
        self.scale_factor = scale_factor
        self._freqs = mx.exp(
            -math.log(max_period)
            * mx.arange(dim // 2, dtype=mx.float32)
            / (dim // 2 - 1)
        )
        self.output_proj = (
            nn.Linear(dim, output_dim, bias=False) if dim != output_dim else None
        )

    def __call__(self, values: mx.array) -> mx.array:
        phase = values[..., None] * self.scale_factor * self._freqs
        embedding = mx.concatenate([mx.cos(phase), mx.sin(phase)], axis=-1)
        if self.output_proj is not None:
            # Quantized linears store packed words. Activations stay floating.
            dtype = self.output_proj.weight.dtype
            if mx.issubdtype(dtype, mx.floating):
                embedding = embedding.astype(dtype)
            embedding = self.output_proj(embedding)
        return embedding


class SentencePieceTokenizer:
    def __init__(self, n_bins: int, tokenizer_path: str) -> None:
        import sentencepiece

        logger.info("Loading sentencepiece tokenizer from %s", tokenizer_path)
        tokenizer_path = download_if_necessary(tokenizer_path)
        self.sp = sentencepiece.SentencePieceProcessor(str(tokenizer_path))
        if n_bins != self.sp.vocab_size():
            raise ValueError(
                f"sentencepiece tokenizer has vocab size={self.sp.vocab_size()} "
                f"but n_bins={n_bins} was specified"
            )

    def encode_ids(self, text: str) -> list[int]:
        return self.sp.encode(text, out_type=int)

    def __call__(self, text: str) -> TokenizedText:
        tokens = self.encode_ids(text)
        return TokenizedText(mx.array([tokens], dtype=mx.int32))

    def decode(self, tokens: list[int]) -> str:
        return self.sp.decode(tokens)


class HuggingFaceTokenizer:
    def __init__(self, n_bins: int, tokenizer_path: str):
        from tokenizers import Tokenizer

        self.tokenizer = Tokenizer.from_file(str(download_if_necessary(tokenizer_path)))
        if self.tokenizer.get_vocab_size() != n_bins:
            raise ValueError("Tokenizer vocabulary does not match n_bins.")

    def encode_ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def __call__(self, text: str) -> TokenizedText:
        tokens = self.encode_ids(text)
        return TokenizedText(mx.array([tokens], dtype=mx.int32))

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=False)


class LUTConditioner(nn.Module):
    def __init__(
        self,
        n_bins: int,
        tokenizer_path: str,
        dim: int,
        output_dim: int,
        tokenizer: str = "sentencepiece",
    ):
        super().__init__()
        tokenizer_cls = (
            HuggingFaceTokenizer
            if tokenizer == "huggingface"
            else SentencePieceTokenizer
        )
        self.tokenizer = tokenizer_cls(n_bins, tokenizer_path)
        self.dim = dim
        self.output_dim = output_dim
        self.embed = nn.Embedding(n_bins + 1, dim)
        self.output_proj = (
            None if dim == output_dim else nn.Linear(dim, output_dim, bias=False)
        )

    def prepare(self, text: str) -> TokenizedText:
        return self.tokenizer(text)

    def __call__(self, inputs: TokenizedText) -> mx.array:
        embeds = self.embed(inputs.tokens)
        if self.output_proj is not None:
            embeds = self.output_proj(embeds)
        return embeds
