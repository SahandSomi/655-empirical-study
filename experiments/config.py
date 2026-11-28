"""Experiment settings from TOML files in configs/, and the command-line options every sweep shares.

Every experiment script reads its default settings from a config file. The order of precedence
is: command-line option > config file > the script's built-in fallback.

    python -m experiments.sweep_gradient_mc                          # configs/sweep.toml
    python -m experiments.sweep_gradient_mc --config my_sweep.toml   # another file
    python -m experiments.sweep_gradient_mc --seeds 5                # override one value

Seeds: a run with ``seeds = N`` and ``seed_start = S`` uses seeds S, S+1, ..., S+N-1. Step-size
(tuning) studies use seed_start = 0; the final comparisons use seed_start = 1000, so they are
measured on seeds that were never used to choose their step sizes.
"""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path

from experiments.parallel import default_workers

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

TUNING_SEED_START = 0  # step-size studies
EVALUATION_SEED_START = 1000  # final comparisons


def load_config(path: Path) -> dict:
    """Read a TOML config file into a dict."""
    with open(path, "rb") as f:
        return tomllib.load(f)


def positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def add_run_args(parser: argparse.ArgumentParser, *, seed_start: int, episodes: int, out_dir: str | None,
                 seeds: int = 30, out_dir_help: str | None = None) -> None:
    """Add the options every sweep script shares: --seeds, --seed-start, --episodes, --workers, --out-dir."""
    parser.add_argument("--seeds", type=positive_int, default=seeds,
                        help="runs per configuration (default: %(default)s)")
    parser.add_argument("--seed-start", type=non_negative_int, default=seed_start,
                        help="first seed; runs use seeds seed_start .. seed_start + seeds - 1 (default: %(default)s)")
    parser.add_argument("--episodes", type=positive_int, default=episodes, help="episodes per run (default: %(default)s)")
    parser.add_argument("--workers", type=positive_int, default=default_workers(),
                        help="worker processes (default: CPU count - 2 = %(default)s)")
    parser.add_argument("--out-dir", type=Path, default=None if out_dir is None else Path(out_dir),
                        help=out_dir_help or "output folder (default: %(default)s)")


def seed_list(args: argparse.Namespace) -> list[int]:
    """The seeds a sweep uses: seed_start, seed_start + 1, ..., seed_start + seeds - 1."""
    return list(range(args.seed_start, args.seed_start + args.seeds))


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
    args = parser.parse_args(argv)
    for key in ("seeds", "seed_start", "episodes", "workers"):  # config values skip argparse's type checks
        minimum = 0 if key == "seed_start" else 1
        if key in vars(args) and not (isinstance(getattr(args, key), int) and getattr(args, key) >= minimum):
            parser.error(f"{key} must be an integer >= {minimum}, got {getattr(args, key)!r}")
    return args
