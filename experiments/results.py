"""Saving results with a manifest, so every output records exactly how it was made.

Each experiment writes its arrays to an .npz file and, next to it, ``manifest.json`` with:

- the experiment name, results file and the shape of every saved array
- every resolved setting (config file + command-line overrides) and the seed list
- the environment definitions in use (configs/env/*.toml)
- the git commit and whether the working tree had uncommitted changes
- Python, numpy and matplotlib versions, platform and CPU count
- start and end time and the duration of the runs
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

from env import maze, random_walk

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "manifest.json"


class Clock:
    """Wall-clock timer for a sweep: ``clock = Clock()`` ... ``clock.stop()`` prints the duration."""

    def __init__(self) -> None:
        self.started_at = _now()
        self.finished_at: str | None = None
        self.seconds: float | None = None
        self._t0 = time.perf_counter()

    def stop(self) -> float:
        self.seconds = time.perf_counter() - self._t0
        self.finished_at = _now()
        print(f"Finished in {self.seconds:.1f} s")
        return self.seconds


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_state() -> dict:
    """Current commit and whether tracked or untracked source files differ from it ("unknown" without git)."""
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {"commit": commit or "unknown", "dirty": "unknown" if status is None else bool(status)}


def _jsonable(value):
    if isinstance(value, Path):
        if value.is_absolute() and value.resolve().is_relative_to(REPO_ROOT):
            value = value.resolve().relative_to(REPO_ROOT)  # repo-relative, so manifests don't depend on where the repo lives
        return value.as_posix()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def build_manifest(experiment: str, results_file: str, arrays: dict, args: argparse.Namespace,
                   seeds: list[int], clock: Clock | None = None) -> dict:
    return {
        "experiment": experiment,
        "results_file": results_file,
        "arrays": {name: list(np.shape(value)) for name, value in arrays.items()},
        "settings": {key: _jsonable(value) for key, value in sorted(vars(args).items())},
        "seeds": [int(s) for s in seeds],
        "env_configs": {"maze": maze.CONFIG, "random_walk": random_walk.CONFIG},
        "git": git_state(),
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "command": " ".join([Path(sys.argv[0]).name, *sys.argv[1:]]),
        },
        "timing": {
            "started_at": clock.started_at if clock else None,
            "finished_at": clock.finished_at if clock else None,
            "seconds": round(clock.seconds, 3) if clock and clock.seconds is not None else None,
        },
    }


def save_results(out_dir: Path, results_file: str, arrays: dict, args: argparse.Namespace, *,
                 experiment: str, seeds: list[int], clock: Clock | None = None) -> Path:
    """Write ``arrays`` to out_dir/results_file (.npz) and out_dir/manifest.json; return the manifest path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / results_file, **arrays)
    manifest = build_manifest(experiment, results_file, arrays, args, seeds, clock)
    path = out_dir / MANIFEST
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path
