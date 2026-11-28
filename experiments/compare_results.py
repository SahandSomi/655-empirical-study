"""Check that two result folders hold identical arrays (used by ``make repro``).

Every .npz file under A must exist under B at the same relative path, with the same keys, and
every array must be exactly equal (NaN counts as equal to NaN). manifest.json and figures are
ignored: they record times and machine details, not results.

    python -m experiments.compare_results results/repro/a results/repro/b

Exit status 0 if everything matches, 1 otherwise.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def arrays_equal(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape or a.dtype.kind != b.dtype.kind:
        return False
    if a.dtype.kind in "fc":
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def compare_dirs(a: Path, b: Path) -> list[str]:
    """Differences between the .npz files under ``a`` and ``b``; an empty list means identical."""
    problems = []
    files = sorted(p.relative_to(a) for p in a.rglob("*.npz"))
    if not files:
        return [f"no .npz files under {a}"]
    extra = sorted(p.relative_to(b) for p in b.rglob("*.npz") if p.relative_to(b) not in set(files))
    problems += [f"{f}: only in {b}" for f in extra]
    for rel in files:
        if not (b / rel).exists():
            problems.append(f"{rel}: missing in {b}")
            continue
        with np.load(a / rel) as da, np.load(b / rel) as db:
            if set(da.files) != set(db.files):
                problems.append(f"{rel}: keys differ ({sorted(da.files)} vs {sorted(db.files)})")
            for key in sorted(set(da.files) & set(db.files)):
                if not arrays_equal(da[key], db[key]):
                    problems.append(f"{rel}[{key}]: arrays differ")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check that two result folders hold identical arrays.")
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    args = parser.parse_args(argv)

    problems = compare_dirs(args.a, args.b)
    n_files = len(list(args.a.rglob("*.npz")))
    if problems:
        print(f"MISMATCH between {args.a} and {args.b}:")
        for p in problems:
            print(f"  {p}")
        return 1
    print(f"Identical: {n_files} results file(s) in {args.a} and {args.b} match exactly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
