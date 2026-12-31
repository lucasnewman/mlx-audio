# Copyright (c) 2026 Prince Canuma and contributors (https://github.com/Blaizzy/mlx-audio)
# Adapted from Meta FAIR Stem Fission (MIT License): https://github.com/facebookresearch/stem-fission

"""Convert official Meta FAIR Stem Fission PyTorch checkpoints to MLX safetensors."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import mlx.core as mx
import numpy as np

from .config import HF_REPO_ID, MODELS, ModelConfig

_FF_SEQ_RE = re.compile(r"(\.feed_forward)\.(0|1|3)\.(weight|bias)$")
_CONV2D_RE = re.compile(r"(^patch_embedding\.weight$|\.conv_(in|out)\.weight$)")
_CONV1D_RE = re.compile(
    r"(adapters\.\d+\.conv\.weight$|time\.conv\.conv\.weight$|downsample\.\d+\.conv\.weight$)"
)


def _separator_group_key(group: tuple[str, ...] | list[str]) -> str:
    return "__".join(group)


def sanitize_key(key: str) -> str:
    """Remap PyTorch Sequential indices to match MLX module attribute names."""
    if ".feed_forward.layers." in key:
        return key
    return _FF_SEQ_RE.sub(r"\1.layers.\2.\3", key)


def sanitize_array(key: str, value: mx.array | np.ndarray) -> mx.array:
    """Transpose PyTorch OIHW/OIK conv weights to MLX OHWI/OKI layouts if needed."""
    arr = value if isinstance(value, mx.array) else mx.array(value)
    if _CONV2D_RE.search(key) and arr.ndim == 4:
        # PyTorch Conv2d: [out, in, kH, kW] -> MLX Conv2d: [out, kH, kW, in]
        # Avoid double-transposing already-converted MLX weights (kH == kW or (4, 16) patch).
        if key.endswith("patch_embedding.weight"):
            if arr.shape[1] == 1 and arr.shape[3] != 1:
                arr = arr.transpose(0, 2, 3, 1)
        elif arr.shape[2] == arr.shape[3] and arr.shape[1] != arr.shape[2]:
            arr = arr.transpose(0, 2, 3, 1)
    elif _CONV1D_RE.search(key) and arr.ndim == 3:
        # PyTorch depthwise Conv1d: [out, 1, K] -> MLX Conv1d: [out, K, 1]
        if arr.shape[1] == 1 and arr.shape[2] != 1:
            arr = arr.transpose(0, 2, 1)
    return arr


def _resolve_dtype(dtype: str) -> mx.Dtype:
    table = {
        "float32": mx.float32,
        "float16": mx.float16,
        "bfloat16": mx.bfloat16,
    }
    if dtype not in table:
        raise ValueError(f"Unsupported dtype '{dtype}'. Choose from: {sorted(table)}")
    return table[dtype]


def _load_pt_file(path: Path) -> dict:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required only to convert official .pt checkpoints. "
            "Install torch or load an already-converted MLX directory."
        ) from exc
    return torch.load(str(path), map_location="cpu", weights_only=True)


def _convert_state_dict(
    state: dict,
    prefix: str,
    target_dtype: mx.Dtype,
) -> dict[str, mx.array]:
    out: dict[str, mx.array] = {}
    for raw_key, tensor in state.items():
        if hasattr(tensor, "detach"):
            np_arr = tensor.detach().cpu().float().numpy()
        else:
            np_arr = np.asarray(tensor, dtype=np.float32)
        key = sanitize_key(raw_key)
        # Official PyTorch checkpoints are strictly OIHW (Conv2d) / OIK (Conv1d).
        if _CONV2D_RE.search(key) and np_arr.ndim == 4:
            np_arr = np.transpose(np_arr, (0, 2, 3, 1))
        elif _CONV1D_RE.search(key) and np_arr.ndim == 3:
            np_arr = np.transpose(np_arr, (0, 2, 1))
        arr = mx.array(np_arr).astype(target_dtype)
        out[f"{prefix}.{key}"] = arr
    return out


def convert_model(
    model_name: str,
    weights_dir: str | Path,
    output_dir: str | Path,
    *,
    dtype: str = "float32",
    download: bool = False,
) -> Path:
    """Convert an official ``facebook/stem-fission`` checkpoint bundle to MLX format."""
    if model_name not in MODELS:
        raise ValueError(f"Unknown model '{model_name}'. Choose from: {list(MODELS)}")

    spec = MODELS[model_name]
    weights_dir = Path(weights_dir).expanduser()
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    target_dtype = _resolve_dtype(dtype)

    needed_files = [spec.encoder_weights, *spec.separator_weights.values()]
    for filename in needed_files:
        file_path = weights_dir / filename
        if not file_path.exists():
            if not download:
                raise FileNotFoundError(f"Missing official weight file: {file_path}")
            from huggingface_hub import hf_hub_download

            hf_hub_download(HF_REPO_ID, filename, local_dir=str(weights_dir))

    mlx_weights: dict[str, mx.array] = {}
    print(f"Converting encoder: {spec.encoder_weights} -> {dtype}")
    enc_state = _load_pt_file(weights_dir / spec.encoder_weights)
    mlx_weights.update(_convert_state_dict(enc_state, "encoder", target_dtype))
    del enc_state

    for group, filename in spec.separator_weights.items():
        group_key = _separator_group_key(group)
        print(f"Converting separator [{group_key}]: {filename} -> {dtype}")
        sep_state = _load_pt_file(weights_dir / filename)
        mlx_weights.update(
            _convert_state_dict(sep_state, f"separators.{group_key}", target_dtype)
        )
        del sep_state

    weights_path = output_dir / "model.safetensors"
    mx.save_safetensors(str(weights_path), mlx_weights)

    config = ModelConfig.from_preset(model_name)
    config_dict = config.to_dict()
    config_dict["dtype"] = dtype
    config_dict["source_repo"] = HF_REPO_ID
    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(config_dict, indent=2) + "\n", encoding="utf-8")

    size_mb = weights_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {weights_path} ({size_mb:.1f} MB, {len(mlx_weights)} tensors)")
    print(f"Wrote {config_path}")
    return output_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Convert official Meta FAIR Stem Fission PyTorch checkpoints to MLX."
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODELS),
        required=True,
        help="Official Stem Fission preset name",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        required=True,
        help="Directory holding official facebook/stem-fission .pt files",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Target directory for model.safetensors and config.json",
    )
    parser.add_argument(
        "--dtype",
        choices=["float32", "float16", "bfloat16"],
        default="float32",
        help="Output weight precision (default: float32)",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download missing official .pt files from Hugging Face",
    )
    args = parser.parse_args(argv)
    convert_model(
        args.model,
        args.weights_dir,
        args.output_dir,
        dtype=args.dtype,
        download=args.download,
    )


if __name__ == "__main__":
    main()
