"""Check the Studio UI in the artifacts produced by `python -m build`."""

import sys
import tarfile
import zipfile
from pathlib import Path


def check_ui_files(files: set[str], artifact: Path) -> None:
    required = {
        "mlx_audio/ui/package.json",
        "mlx_audio/ui/.eslintrc.json",
        "mlx_audio/ui/next.config.mjs",
        "mlx_audio/ui/tailwind.config.ts",
        "mlx_audio/ui/tsconfig.json",
        "mlx_audio/ui/app/layout.tsx",
        "mlx_audio/ui/app/globals.css",
        "mlx_audio/ui/app/fonts/GeistVF.woff",
        "mlx_audio/ui/app/speech-to-text/[id]/page.tsx",
        "mlx_audio/ui/components/theme-provider.tsx",
    }
    missing = required - files
    assert not missing, f"{artifact.name} is missing {sorted(missing)}"
    generated = sorted(
        name
        for name in files
        if name.startswith(("mlx_audio/ui/node_modules/", "mlx_audio/ui/.next/"))
    )
    assert (
        not generated
    ), f"{artifact.name} includes generated UI files: {generated[:5]}"


if __name__ == "__main__":
    dist = Path(sys.argv[1])
    (sdist,) = dist.glob("*.tar.gz")
    with tarfile.open(sdist) as archive:
        # The sdist wraps all the project files in a versioned directory.
        check_ui_files({m.name.split("/", 1)[1] for m in archive if m.isfile()}, sdist)
    (wheel,) = dist.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        check_ui_files(set(archive.namelist()), wheel)
