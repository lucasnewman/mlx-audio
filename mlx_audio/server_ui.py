"""Helpers for starting the optional Studio UI."""

from pathlib import Path


def require_ui_assets(ui_path: Path) -> Path:
    """Return the UI path or explain how to get the source-only UI assets."""
    if not ui_path.is_dir():
        raise FileNotFoundError(
            "The Studio UI files are not included in this installation. "
            "Install MLX-Audio from a source checkout to use --start-ui; "
            "see docs/guides/web-ui-api-server.md."
        )
    return ui_path
