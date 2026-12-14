"""Locate an Irodori-TTS checkout for the differential text tests.

A checkout ships the text normalisation of one version only, so a test has to
ask which one is on disk before comparing a port against it.
"""

from __future__ import annotations

import importlib.util
import os
from types import ModuleType
from typing import Optional

_RELATIVE_PATH = ("irodori_tts", "text_normalization.py")


def upstream_normalization_path() -> Optional[str]:
    """The reference module's path, from $IRODORI_TTS_UPSTREAM or the ghq tree."""
    roots = []
    env_root = os.environ.get("IRODORI_TTS_UPSTREAM")
    if env_root:
        roots.append(env_root)
    roots.append(os.path.expanduser("~/ghq/github.com/Aratako/Irodori-TTS"))
    for root in roots:
        path = os.path.join(root, *_RELATIVE_PATH)
        if os.path.isfile(path):
            return path
    return None


def load_upstream_normalization() -> Optional[ModuleType]:
    """Import the reference module by path, or None when there is no checkout."""
    path = upstream_normalization_path()
    if path is None:
        return None
    spec = importlib.util.spec_from_file_location("_irodori_upstream_tn", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def upstream_normalization_version(module: ModuleType) -> int:
    """5 for a v5 checkout, else 4.

    Probes behaviour rather than internals: v5 turns an ideographic space into
    a space and keeps ";", where v1-v4 drops both.
    """
    if module.normalize_text("　") == " " and module.normalize_text(";") == ";":
        return 5
    return 4
