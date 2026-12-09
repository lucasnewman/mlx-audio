"""Helpers for starting the optional Studio UI."""

from pathlib import Path


def require_ui_assets(ui_path: Path) -> Path:
    """Return the UI directory containing the npm project."""
    manifest = ui_path / "package.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"The Studio UI manifest is missing at {manifest}. "
            "Reinstall mlx-audio to restore the files required by --start-ui."
        )
    return ui_path
