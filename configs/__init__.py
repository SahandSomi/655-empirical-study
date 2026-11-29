"""Every setting lives in this folder as a TOML file.

- ``configs/<script>.toml``: one experiment's settings (read by ``experiments.config``)
- ``configs/env/<name>.toml``: an environment's definition (read by ``env.maze`` and
  ``env.random_walk`` when they are imported), shared by every experiment and test
"""

from __future__ import annotations

import tomllib
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parent
ENV_CONFIG_DIR = CONFIG_DIR / "env"


def load_config(path: Path) -> dict:
    """Read a TOML config file into a dict."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def load_env_config(name: str) -> dict:
    """Read configs/env/<name>.toml, the definition of one environment."""
    return load_config(ENV_CONFIG_DIR / f"{name}.toml")
