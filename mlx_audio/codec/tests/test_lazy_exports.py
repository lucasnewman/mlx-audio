"""Public codec imports should not initialize every other decoder."""

import subprocess
import sys

import pytest

from mlx_audio import codec


def test_mimi_import_does_not_load_unrelated_codecs():
    # The test runner may already have imported these during collection.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from mlx_audio.codec.models.mimi.modules.conv import Conv1d
from mlx_audio.codec import Mimi
assert "mlx_audio.codec.models.stepaudio2" not in sys.modules
assert "mlx_audio.tts.models.chatterbox" not in sys.modules
assert "mlx_audio.codec.models.encodec" not in sys.modules
""",
        ],
        check=True,
    )


def test_public_codec_exports():
    models = codec.models
    assert set(models.__all__) == set(codec.__all__) | {"SNAC"}
    for name in codec.__all__:
        assert name in dir(codec) and name in dir(models)
        assert getattr(codec, name) is getattr(models, name)
    assert models.SNAC is models.snac.SNAC
    with pytest.raises(AttributeError):
        getattr(codec, "SNAC")
    with pytest.raises(AttributeError):
        getattr(models, "missing_codec")
