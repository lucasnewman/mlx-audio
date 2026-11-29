"""Loading utilities for video-to-audio models."""

from pathlib import Path
from typing import Any, Union

import mlx.nn as nn

from mlx_audio.utils import base_load_model

MODEL_REMAPPING = {
    "hunyuanvideo_foley": "hunyuanvideo_foley",
}


def load_model(
    model_path: Union[str, Path],
    lazy: bool = False,
    strict: bool = True,
    **kwargs: Any,
) -> nn.Module:
    """Load a video-to-audio model from a local path or Hugging Face repository."""
    return base_load_model(
        model_path=model_path,
        category="v2a",
        model_remapping=MODEL_REMAPPING,
        lazy=lazy,
        strict=strict,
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
