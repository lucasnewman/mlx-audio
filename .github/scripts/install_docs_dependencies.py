"""Install the docs extra on its own. Mkdocstrings reads the source tree directly."""

import subprocess
import sys
import tomllib
from pathlib import Path

pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
with pyproject.open("rb") as file:
    requirements = tomllib.load(file)["project"]["optional-dependencies"]["docs"]

subprocess.run([sys.executable, "-m", "pip", "install", *requirements], check=True)
