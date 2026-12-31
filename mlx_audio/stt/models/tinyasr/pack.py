"""Reader for TinyASR's self-contained TZF3–7 language packs."""

import gzip
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import numpy as np

# Prefer dedicated packs for languages that also occur in a multilingual pack.
PACKS = """
am ar be bg-sr-hr-bs-sl-mk bn el en-ru-uk en-es-it-pt en-fa en-km fa fr-de
gu-bn-pa-si-or-as he hi-mr-ur hu-fi-et id-ms ja ka-hy kk-ky ko ku lt-lv mn my
nl-sv-no-da-is-af pl-cs-sk ro-sq ta-te-kn-ml tg th-lo tk tr-az tt-ba uz vi yue zh
""".split()
ALIASES = {
    "nb": "no-Bokmål",
    "nn": "no-Nynorsk",
    "zh-cn": "zh-Hans",
    "zh-tw": "zh-Hant",
}


def normalize(language):
    code = language.strip().lower().replace("_", "-")
    return ALIASES.get(code, code).lower()


def pack_for_language(language):
    base = normalize(language).split("-")[0]
    if base in PACKS:
        return base
    for pack in PACKS:
        if base in pack.split("-"):
            return pack
    raise ValueError(f"No TinyASR pack for language {language!r}")


@dataclass
class StackConfig:
    dim: int
    layers: int
    factor: int
    heads: int
    query: int
    value: int
    pos: int
    kernel: int
    ff: int


@dataclass
class ModelConfig:
    stacks: list[StackConfig]
    languages: list[str]
    tokens: list[str]
    text: dict[str, str]
    shared: int
    lang_size: int
    first_block_all: bool
    context: int
    zapformer: bool
    lang_dec: bool
    lstm: bool
    durations: int
    conv2: int = 0
    pos_dim: int = 48
    output_factor: int = 2
    chunk: int = 16
    left_context: int = 128
    model_type: str = "tinyasr"

    @classmethod
    def from_pack(cls, cfg, text, tokens, weights):
        if not 1 <= cfg["n_stacks"] <= 16 or not 1 <= cfg["n_langs"] <= 256:
            raise ValueError("Invalid TinyASR stack or language count")
        stacks = []
        for i in range(cfg["n_stacks"]):
            dim = cfg[f"encoder_dim.{i}"]
            stacks.append(
                StackConfig(
                    dim,
                    cfg[f"num_encoder_layers.{i}"],
                    cfg[f"downsampling_factor.{i}"],
                    cfg[f"num_heads.{i}"],
                    cfg[f"query_head_dim.{i}"],
                    cfg[f"value_head_dim.{i}"],
                    cfg[f"pos_head_dim.{i}"],
                    cfg[f"cnn_module_kernel.{i}"],
                    cfg.get(f"feedforward_dim.{i}", min(4 * dim, 1536)),
                )
            )
        languages = [text[f"lang.{i}"] for i in range(cfg["n_langs"])]
        if (
            cfg["shared"] < 1
            or cfg["lang_size"] < 0
            or cfg["shared"] + len(languages) * cfg["lang_size"] != len(tokens)
        ):
            raise ValueError("Invalid TinyASR language or vocabulary layout")
        # Reject invalid geometry before constructing layers or advancing a live window.
        if not 1 <= cfg["chunk"] <= 1024 or not 1 <= cfg["context"] <= 16:
            raise ValueError("Invalid TinyASR chunk or decoder context")
        for stack in stacks:
            if not (
                1 <= stack.layers <= 64
                and 1 <= stack.dim <= 4096
                and 1 <= stack.factor <= 64
                and cfg["chunk"] % stack.factor == 0
                and stack.factor <= cfg["left_context"]
            ):
                raise ValueError("Invalid TinyASR encoder stack")
        return cls(
            stacks=stacks,
            languages=languages,
            tokens=tokens,
            text=text,
            shared=cfg["shared"],
            lang_size=cfg["lang_size"],
            first_block_all=bool(cfg.get("first_block_all", 1)),
            context=cfg["context"],
            zapformer=text.get("arch") == "zapformer" or cfg.get("arch") == 1,
            lang_dec="lang_dec.weight" in weights,
            lstm="decoder.lstm_proj.weight" in weights,
            durations=(
                weights["joiner.duration_linear.bias"].size
                if "joiner.duration_linear.bias" in weights
                else 0
            ),
            conv2=cfg.get("dec_conv2_k", 0),
            pos_dim=cfg.get("pos_dim", 48),
            output_factor=cfg.get("output_downsampling_factor", 2),
            chunk=cfg["chunk"],
            left_context=cfg["left_context"],
        )

    def language_id(self, language):
        if language is None:
            return 0
        codes = [normalize(code) for code in self.languages]
        code = normalize(language)
        if code in codes:
            return codes.index(code)
        # e.g. "zh" defaults to zh-Hans, and "uz" to uz-Latn (not English).
        for i, tag in enumerate(codes):
            if tag.split("-")[0] == code:
                return i
        raise ValueError(
            f"TinyASR pack supports {', '.join(self.languages)}, got {language!r}"
        )

    def piece(self, token, lang):
        piece = self.tokens[token]
        if token == 12 or piece.startswith("<"):  # End of utterance or control token.
            return ""
        quotes = self.text.get(f"lang.{lang}.quotes", "«»")
        return piece.replace("«", quotes[0]).replace("»", quotes[1])

    def token_ids(self, lang):
        size = self.lang_size
        ids = list(
            range(self.shared + (size if self.first_block_all or lang == 0 else 0))
        )
        if lang:
            start = self.shared + lang * size
            ids.extend(range(start, start + size))
        # Some packs share a vocabulary but reserve letters for specific scripts.
        own = [
            set(self.text.get(f"lang.{i}.own", "")) for i in range(len(self.languages))
        ]
        forbidden = set.union(*own) - own[lang]
        return [i for i in ids if forbidden.isdisjoint(self.tokens[i])]


class _Reader:
    def __init__(self, data):
        self.data = memoryview(data)
        self.pos = 0

    def take(self, n):
        start = self.pos
        self.pos += n
        if self.pos > len(self.data):
            raise ValueError("Truncated TinyASR pack")
        return self.data[start : self.pos]

    def number(self, fmt="I"):
        return struct.unpack("<" + fmt, self.take(struct.calcsize("<" + fmt)))[0]

    def string(self):
        return self.take(self.number("H")).tobytes().decode("utf-8")

    def array(self, count, dtype):
        self.take(-self.pos % 4)
        return np.frombuffer(self.take(count * np.dtype(dtype).itemsize), dtype=dtype)

    def tensor(self, key, weights):
        kind, ndim = self.number("B"), self.number("B")
        shape = tuple(self.number() for _ in range(ndim))
        if kind == 0:
            weights[key] = mx.array(self.array(math.prod(shape), "<f4").reshape(shape))
            return
        if kind != 1 or not shape or not all(shape):
            raise ValueError(f"Invalid TinyASR tensor {key}")
        bits, group, fp16 = self.number("B"), self.number(), self.number("B")
        if bits not in (4, 8) or not group or fp16 > 1:
            raise ValueError(f"Invalid TinyASR quantization for {key}")
        rows, cols = shape[0], math.prod(shape[1:])
        stride = (cols + group - 1) // group * group
        count = rows * stride
        codes = self.array((count * bits + 7) // 8, "u1")
        scales = self.array(count // group, "<f2" if fp16 else "<f4").astype(np.float32)
        scales = scales.reshape(rows, -1)

        # TZF stores low nibbles first, exactly as MLX does. Shift signed int8
        # into unsigned codes and express the zero point as an affine bias.
        if ndim == 2 and key.endswith(".weight") and stride == cols and group % 64 == 0:
            prefix = key.removesuffix("weight")
            if bits == 8:
                codes = codes ^ 128
            weights[key] = mx.array(codes.view("<u4").reshape(rows, -1))
            scale = mx.array(np.repeat(scales, group // 64, axis=1))
            weights[prefix + "scales"] = scale
            weights[prefix + "biases"] = -(1 << (bits - 1)) * scale
            return

        # Convolutions, LSTM gates and padded rows have non-MLX group layouts.
        if bits == 4:
            codes = (
                np.stack((codes & 15, codes >> 4), axis=-1)
                .reshape(-1)[:count]
                .astype(np.int8)
                - 8
            )
        else:
            codes = codes.view(np.int8)
        values = codes.reshape(rows, -1, group) * scales[..., None]
        weights[key] = mx.array(values.reshape(rows, stride)[:, :cols].reshape(shape))


def read_pack(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        # Bound decompression. Released packs are under 64 MiB unpacked.
        limit = 128 << 20
        data = f.read(limit + 1)
        if len(data) > limit:
            raise ValueError("TinyASR pack exceeds the 128 MiB size limit")
        reader = _Reader(data)
    if reader.take(4) not in (b"TZF3", b"TZF4", b"TZF5", b"TZF6", b"TZF7"):
        raise ValueError("Unsupported TinyASR pack format")
    cfg = {reader.string(): reader.number("i") for _ in range(reader.number())}
    text = {reader.string(): reader.string() for _ in range(reader.number())}
    weights = {}
    for _ in range(reader.number()):
        key = reader.string()
        if key in weights:
            raise ValueError(f"Duplicate TinyASR tensor {key}")
        reader.tensor(key, weights)
    tokens = [reader.string() for _ in range(reader.number())]
    if reader.pos != len(reader.data):
        raise ValueError("Unexpected trailing bytes in TinyASR pack")
    return ModelConfig.from_pack(cfg, text, tokens, weights), weights
