from pathlib import Path

import pytest

from mlx_audio.server_ui import require_ui_assets


def test_require_ui_assets_returns_existing_directory(tmp_path: Path):
    ui_path = tmp_path / "ui"
    ui_path.mkdir()

    assert require_ui_assets(ui_path) == ui_path


def test_require_ui_assets_explains_missing_packaged_ui(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="source checkout.*--start-ui"):
        require_ui_assets(tmp_path / "missing-ui")
