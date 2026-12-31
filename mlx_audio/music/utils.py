"""Loading utilities for music generation models."""

from pathlib import Path
from typing import Any, Union

import mlx.nn as nn

from mlx_audio.registry import model_type_from_config
from mlx_audio.utils import (
    base_load_model,
    get_model_name_parts,
    get_model_path,
    load_config,
)

MODEL_REMAPPING = {
    "ace_music": "ace_music",
    "ace-music-v1-flash": "ace_music",
    "minimax_music3": "minimax_music3",
    "stable_audio_3": "stable_audio_3",
}


def load_model(
    model_path: Union[str, Path],
    lazy: bool = False,
    strict: bool = True,
    **kwargs: Any,
) -> nn.Module:
    """Load a music model from a local path or Hugging Face repository."""
    # Inspect metadata first: multi-component checkpoints can contain several
    # backend-specific copies of the weights that should not all be downloaded.
    source = kwargs.pop("source_model_path", model_path)
    kwargs.setdefault("model_name_parts", get_model_name_parts(model_path))
    revision = kwargs.get("revision")
    force_download = kwargs.get("force_download", False)
    path = get_model_path(
        str(model_path),
        revision=revision,
        force_download=force_download,
        allow_patterns=["config.json"],
    )
    model_type = kwargs.get("model_type") or model_type_from_config(load_config(path))
    if MODEL_REMAPPING.get(model_type) == "ace_music":
        from .models.ace_music.config import DOWNLOAD_PATTERNS

        kwargs.setdefault("allow_patterns", DOWNLOAD_PATTERNS)
    model_path = get_model_path(
        str(model_path),
        revision=revision,
        force_download=force_download,
        allow_patterns=kwargs.pop("allow_patterns", None),
    )
    return base_load_model(
        model_path=model_path,
        category="music",
        model_remapping=MODEL_REMAPPING,
        lazy=lazy,
        strict=strict,
        source_model_path=source,
        **kwargs,
    )


def load(
    model_path: Union[str, Path],
    lazy: bool = False,
    strict: bool = True,
    **kwargs: Any,
) -> nn.Module:
    """Alias for :func:`load_model`."""
    return load_model(model_path, lazy=lazy, strict=strict, **kwargs)


__all__ = ["MODEL_REMAPPING", "load", "load_model"]
