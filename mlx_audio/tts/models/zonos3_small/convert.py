"""Convert Zyphra/ZONOS3-Small's released weights to MLX safetensors.

    python -m mlx_audio.tts.models.zonos3_small.convert SOURCE OUTPUT --experts nvfp4

``SOURCE`` is the repository's ``zonos3`` directory. The released expert
quantizations are carried over as they are, never requantized: ``nvfp4`` codes and
scales are copied, and ``q8`` codes are stored as the same values in MLX's affine
form. Dense weights stay in their released bfloat16. ``bf16`` experts are untested at
full size.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import struct
from pathlib import Path

import mlx.core as mx
import numpy as np

from ..zonos3.weights import encode_name
from .config import LMConfig

_SHARD_BYTES = 5_000_000_000
_NUMPY = {
    "F32": np.float32,
    "BF16": np.uint16,
    "I8": np.int8,
    "U8": np.uint8,
    "F8_E4M3": np.uint8,
}


class Source:
    """Memory-mapped safetensors, including dtypes ``mx.load`` does not read."""

    def __init__(self, path: Path):
        with open(path, "rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(size))
        self.metadata = self.header.pop("__metadata__", {})
        self.data = np.memmap(path, np.uint8, "r", offset=8 + size)

    def __iter__(self):
        return iter(self.header)

    def raw(self, name: str) -> np.ndarray:
        spec = self.header[name]
        lo, hi = spec["data_offsets"]
        return self.data[lo:hi].view(_NUMPY[spec["dtype"]]).reshape(spec["shape"])

    def __getitem__(self, name: str) -> mx.array:
        out = mx.array(self.raw(name))
        if self.header[name]["dtype"] == "BF16":
            out = out.view(mx.bfloat16)
        return out


_TOP = {
    "emb.audio0": "embed_audio0.weight",
    "emb.audio1": "embed_audio1.weight",
    "emb.text": "embed_text.weight",
    "queries": "depth_queries",
    "out_norm": "norm",
    "head.audio": "audio_head.weight",
    "head.text": "text_head.weight",
}
_LAYER = {
    "attn_norm": "mixer_norm",
    "ffn_norm": "ffn_norm",
    "gdn_in": "mixer.in_proj.weight",
    "attn_in": "mixer.in_proj.weight",
    "wo": "mixer.out_proj.weight",
    "conv": "mixer.conv",
    "out_weight": "mixer.norm",
    "A_log": "mixer.A_log",
    "dt_bias": "mixer.dt_bias",
    "temp_abs": "mixer.temperature",
    "ffn_in": "ffn.in_proj.weight",
    "ffn_out": "ffn.out_proj.weight",
    "latent_up": "ffn.out_proj.weight",
    "router_bias": "ffn.router_bias",
}


def lm_name(name: str) -> str:
    if name in _TOP:
        return "lm." + _TOP[name]
    layer, rest = re.fullmatch(r"l(\d+)\.(\w+)", name).groups()
    return f"lm.layers.{layer}.{_LAYER[rest]}"


def expert_matrix(src: Source, name: str, fmt: str) -> dict[str, mx.array]:
    """``ExpertMatrix`` arrays of one source matrix such as ``l1.w13``."""
    if fmt == "bf16":
        return {"weight": src[name]}
    if fmt == "nvfp4":
        packed = src.raw(name + ".packed")
        words = mx.array(np.ascontiguousarray(packed).view("<u4"))
        return {
            "weight": words,
            "scales": mx.array(src.raw(name + ".block_scale")),
            "global_scale": src[name + ".global_scale"],
        }
    # q * s == (q + 128) * s - 128 * s
    codes = (src.raw(name + ".q").view(np.uint8) ^ 0x80).view("<u4")
    scale = src[name + ".s"][..., None]
    scale = mx.contiguous(mx.repeat(scale, codes.shape[-1] * 4 // 128, axis=-1))
    return {"weight": mx.array(codes), "scales": scale, "biases": -128 * scale}


def wave_encoder(src: Source) -> tuple[dict, dict[str, mx.array]]:
    layout = json.loads(src.metadata["layout"])
    names = {
        "ffn.0.weight": "ffn_in.weight",
        "ffn.3.weight": "ffn_out.weight",
    }
    weights, stages = {}, []
    for i, stage in enumerate(layout["stages"]):
        prefix = stage["prefix"] + "."
        mine = [n for n in src if n.startswith(prefix)]
        shape = lambda n: src.header[prefix + n]["shape"]
        has_input = prefix + "input_proj.weight" in mine
        out_width, width = shape("output_proj.weight")
        stages.append(
            {
                "width": width,
                "input_width": shape("input_proj.weight")[1] if has_input else 0,
                "output_width": out_width,
                "ffn": shape("layers.0.ffn.0.weight")[0],
                "layers": 1
                + max(
                    int(m[1]) for n in mine if (m := re.search(r"\.layers\.(\d+)\.", n))
                ),
                "heads": stage["heads"],
                "context": stage["context"],
                "merge_after": stage["merge_after"],
            }
        )
        for n in mine:
            new = n[len(prefix) :]
            for old, replacement in names.items():
                new = new.replace(old, replacement)
            weights[f"wave_encoder.stages.{i}.{new}"] = src[n]
    if len(weights) != len(list(src)):
        raise ValueError("unrecognized wave encoder tensors")
    layout["stages"] = stages
    layout.pop("source", None)
    return layout, weights


def compressor(src: Source) -> dict[str, mx.array]:
    names = {
        "proj.weight": "proj.weight",
        "proj.bias": "proj.bias",
        "enc.in_norm.weight": "in_norm",
        "enc.w_in.weight": "in_proj.weight",
        "enc.out_norm.weight": "out_norm",
        "enc.proj1.weight": "out_proj1.weight",
        "enc.proj2.weight": "out_proj2.weight",
    }
    layer = {
        "attention_norm.weight": "attention_norm",
        "wqkv.weight": "qkv.weight",
        "temp": "temperature",
        "wo.weight": "out_proj.weight",
        "ffn_norm.weight": "ffn_norm",
        "w13.weight": "ffn_in.weight",
        "w2.weight": "ffn_out.weight",
    }
    out = {}
    for n in src:
        if n.startswith("deq."):  # codec codes -> latents; the wave encoder replaces it
            continue
        if m := re.fullmatch(r"enc\.layers\.(\d+)\.(.+)", n):
            new = f"layers.{m[1]}.{layer[m[2]]}"
        else:
            new = names[n]
        value = src[n]
        out["compressor." + new] = value.reshape(-1) if n.endswith(".temp") else value
    return out


def codec(src: Source, out: Path) -> None:
    """The codec decoder in ZONOS3-Mini's native layout (``zonos3.codec``)."""
    tables: dict[str, mx.array] = {}
    matrices: dict[str, mx.array] = {}
    used = set()

    def get(name):
        used.add(name)
        return src[name]

    def f32(name):
        return get(name).astype(mx.float32)

    def lookup(new, old):
        codebook = f32(old + ".codebook.weight")
        tables[new + ".table"] = codebook @ f32(old + ".out_proj.weight")[..., 0].T
        tables[new + ".bias"] = f32(old + ".out_proj.bias")
        used.update((old + ".in_proj.weight", old + ".in_proj.bias"))  # encoding only

    def convnext(new, old):
        tables[new + ".dw.weight"] = f32(old + ".dwconv.weight")[:, 0]
        tables[new + ".dw.bias"] = f32(old + ".dwconv.bias")
        for part in ("weight", "bias"):
            tables[f"{new}.norm.{part}"] = f32(f"{old}.norm.{part}")
        for i in (1, 2):
            matrices[f"{new}.pw{i}.weight"] = get(f"{old}.pwconv{i}.weight")
            tables[f"{new}.pw{i}.bias"] = f32(f"{old}.pwconv{i}.bias")

    lookup("sem", "quantizer.semantic_quantizer")
    for i in range(9):
        lookup(f"res.{i}", f"quantizer.residual_quantizers.{i}")
    tables["res.bias"] = sum(tables[f"res.{i}.bias"] for i in range(9))
    for i in range(4):
        convnext(f"sem_head.{i}", f"quantizer.semantic_head.{i}")
    matrices["sem_head.out.weight"] = get("quantizer.semantic_head.4.weight")[..., 0]
    tables["sem_head.out.bias"] = f32("quantizer.semantic_head.4.bias")
    layers = []
    for s in range(5):
        old, new = f"transformer_stages.{s}", f"stage.{s}"
        matrices[new + ".in.weight"] = get(old + ".input_proj.weight")
        if s < 4:
            matrices[new + ".out.weight"] = get(old + ".output_proj.weight")
        depth = 1 + max(
            int(m[1])
            for n in src
            if (m := re.match(re.escape(old) + r"\.layers\.(\d+)\.", n))
        )
        layers.append(depth)
        for i in range(depth):
            a, b = f"{old}.layers.{i}", f"{new}.l{i}"
            for x, y in (
                ("qkv", "qkv"),
                ("attention_out", "wo"),
                ("ffn_input", "ffn1"),
                ("ffn_output", "ffn2"),
            ):
                matrices[f"{b}.{y}.weight"] = get(f"{a}.{x}.weight")
            for norm in ("norm1", "norm2"):
                for part in ("weight", "bias"):
                    tables[f"{b}.{norm}.{part}"] = f32(f"{a}.{norm}.{part}")
            tables[b + ".attn_scale"] = f32(a + ".attention_scale")
            tables[b + ".ffn_scale"] = f32(a + ".ffn_scale")
    head_depth = 1 + max(
        int(m[1]) for n in src if (m := re.match(r"head\.blocks\.(\d+)\.", n))
    )
    for i in range(head_depth):
        convnext(f"head.{i}", f"head.blocks.{i}")
    n_fft = []
    for i in range(2):
        matrices[f"head.out.{i}.weight"] = get(f"head.outs.{i}.weight")
        tables[f"head.out.{i}.bias"] = f32(f"head.outs.{i}.bias")
        n = matrices[f"head.out.{i}.weight"].shape[0] - 2
        n_fft.append(n)
        tables[f"head.window.{i}"] = mx.array(
            (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)
        )
    for part in ("weight", "bias"):
        tables[f"head.norm.{part}"] = f32(f"head.norm.{part}")
    tables["head.mixer.weight"] = f32("head.mixer.weight")[0]
    tables["resample.kernel"] = f32("to_external_kernel")[:, 0]
    if set(src) - used:
        raise ValueError(f"unused codec tensors: {sorted(set(src) - used)[:5]}")
    arch = "mossdual_istft"
    widths = [matrices[f"stage.{s}.in.weight"].shape for s in range(5)]
    meta = {
        "sample_rate": 44100,
        "internal_sample_rate": 44160,
        "frame_rate": 15,
        "hop": 2940,
        "internal_hop": 2944,
        "n_codebooks": 10,
        "codebook_size": 4096,
        "latent_dim": 1024,
        "semantic_dim": 768,
        "sem_head.depth": 4,
        "head.depth": head_depth,
        "head.hop": 184,
        "head.n_fft": n_fft,
        "head.max_log_magnitude": math.log(100.0),
        "headroom_db": float(src.metadata["headroom_db"]),
        "ln_eps": 1e-5,
        "convnext_eps": 1e-6,
        "stage.in_dim": [w[1] for w in widths],
        "stage.out_dim": [matrices[f"stage.{s}.out.weight"].shape[0] for s in range(4)]
        + [0],
        "stage.d_model": [w[0] for w in widths],
        "stage.n_head": [20, 12, 12, 12, 12],
        "stage.n_ff": [4 * w[0] for w in widths],
        "stage.context": [150, 300, 480, 480, 480],
        "stage.n_layer": layers,
        "stage.patch": [2, 2, 2, 2, 1],
        "resample.orig": 736,
        "resample.new": 735,
        "resample.width": 17,
    }
    specs, weights = {}, {}
    for group, matrix in ((tables, False), (matrices, True)):
        for name, value in group.items():
            dtype = str(value.dtype).rsplit(".", 1)[-1]
            specs[name] = {"shape": value.shape, "matrix": matrix, "dtype": dtype}
            key = encode_name(name)
            weights[f"matrices.{key}.weight" if matrix else f"tables.{key}"] = value
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(out / "model.safetensors"), weights, {"format": "mlx"})
    metadata = {"general.architecture": arch}
    metadata |= {f"{arch}.{k}": v for k, v in meta.items()}
    (out / "config.json").write_text(
        json.dumps({"metadata": metadata, "tensors": specs}, indent=1)
    )


class Writer:
    """Writes shards as they fill, so one shard at most is in memory."""

    def __init__(self, out: Path):
        self.out, self.files, self.total = out, [], 0
        self._reset()

    def _reset(self):
        self.pending, self.size = {}, 0

    def add(self, weights: dict[str, mx.array]) -> None:
        self.pending |= weights
        self.size += sum(w.nbytes for w in weights.values())
        if self.size >= _SHARD_BYTES:
            self.flush()

    def flush(self) -> None:
        if not self.pending:
            return
        path = self.out / f"part-{len(self.files):05d}.safetensors"
        mx.save_safetensors(str(path), self.pending, {"format": "mlx"})
        self.files.append((path, list(self.pending)))
        self.total += self.size
        self._reset()
        mx.clear_cache()

    def finish(self) -> None:
        self.flush()
        index = {}
        for i, (path, names) in enumerate(self.files, 1):
            name = f"model-{i:05d}-of-{len(self.files):05d}.safetensors"
            path.rename(self.out / name)
            index |= dict.fromkeys(names, name)
        (self.out / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {"total_size": self.total},
                    "weight_map": dict(sorted(index.items())),
                },
                indent=2,
            )
        )


def convert(source: str | Path, output: str | Path, experts: str = "nvfp4") -> Path:
    source, out = Path(source), Path(output)
    out.mkdir(parents=True)
    released = json.loads((source / "config.json").read_text())
    c = LMConfig.from_dict(released["model"])
    writer = Writer(out)
    dense = Source(source / "lm_dense.safetensors")
    writer.add({lm_name(n): dense[n] for n in dense})
    layout, weights = wave_encoder(Source(source / "wave_encoder.safetensors"))
    writer.add(weights)
    writer.add(compressor(Source(source / "refcomp.safetensors")))
    src = Source(source / f"lm_experts_{experts}.safetensors")
    for layer in range(c.n_layers):
        if not c.is_moe(layer):
            continue
        for old, new in (("w13", "experts_in"), ("w2", "experts_out")):
            arrays = expert_matrix(src, f"l{layer}.{old}", experts)
            prefix = f"lm.layers.{layer}.ffn.{new}."
            writer.add({prefix + k: v for k, v in arrays.items()})
    writer.finish()
    codec(Source(source / "codec_decoder.safetensors"), out / "codec")
    shutil.copyfile(source / "tokenizer.json", out / "tokenizer.json")
    config = {
        "model_type": "zonos3_small",
        "architectures": ["Zonos3SmallForConditionalGeneration"],
        "sample_rate": 44100,
        "experts": experts,
        "lm": {k: getattr(c, k) for k in c.__dataclass_fields__},
        "wave_encoder": layout,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--experts", choices=("nvfp4", "q8", "bf16"), default="nvfp4")
    args = parser.parse_args()
    print(convert(args.source, args.output, args.experts))


if __name__ == "__main__":
    main()
