"""Exercise the eager SNAC imports without downloading a checkpoint."""

import sys
from contextlib import contextmanager
from importlib import import_module
from unittest.mock import patch

from mlx_audio.codec.models.snac import SNAC
from mlx_audio.codec.tests.test_snac import config as snac_config
from mlx_audio.tts import models


@contextmanager
def snac_backend(name):
    package = f"{models.__name__}.{name}"
    module = f"{package}.{name}"
    if module in sys.modules:
        yield sys.modules[module]
        return

    with patch.object(SNAC, "from_pretrained", return_value=SNAC(**snac_config)):
        backend = import_module(module)
    try:
        yield backend
    finally:
        # A later production import must load its own pretrained codec.
        del sys.modules[module]
        del sys.modules[package]
        delattr(models, name)
