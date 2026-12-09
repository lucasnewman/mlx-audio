from pathlib import Path

import pytest

from mlx_audio.server_ui import require_ui_assets


def test_require_ui_assets_returns_project_directory(tmp_path: Path):
    ui_path = tmp_path / "ui"
    ui_path.mkdir()
    (ui_path / "package.json").write_text("{}")

    assert require_ui_assets(ui_path) == ui_path


@pytest.mark.parametrize("directory", [".", "missing-ui"])
def test_require_ui_assets_explains_missing_manifest(tmp_path: Path, directory: str):
    with pytest.raises(FileNotFoundError, match=r"package\.json.*--start-ui"):
        require_ui_assets(tmp_path / directory)
