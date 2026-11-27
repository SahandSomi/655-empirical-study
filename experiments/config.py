"""Experiment settings from TOML files in configs/.

Every experiment script reads its default settings from a config file. The order of precedence
is: command-line option > config file > the script's built-in fallback.

    python -m experiments.sweep_gradient_mc                          # configs/sweep.toml
    python -m experiments.sweep_gradient_mc --config my_sweep.toml   # another file
    python -m experiments.sweep_gradient_mc --seeds 5                # override one value
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def load_config(path: Path) -> dict:
    """Read a TOML config file into a dict."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def parse_args(parser: argparse.ArgumentParser, argv: list[str] | None, default_config: str) -> argparse.Namespace:
    """Parse ``argv``, taking defaults from a config file (``--config``, default configs/<default_config>).

    Raises:
        SystemExit: Through ``parser.error`` if the config file has a key the script doesn't know,
            so a typo can't be silently ignored.
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=CONFIG_DIR / default_config)
    config_path = pre.parse_known_args(argv)[0].config

    known_keys = set(vars(parser.parse_args([])))
    config = load_config(config_path)
    unknown = sorted(set(config) - known_keys)
    if unknown:
        parser.error(f"unknown setting(s) {unknown} in {config_path}; allowed: {sorted(known_keys)}")

    parser.add_argument("--config", type=Path, default=config_path, help="TOML file with the settings (default: %(default)s)")
    parser.set_defaults(**config)
    return parser.parse_args(argv)
