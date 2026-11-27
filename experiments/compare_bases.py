"""Fourier vs polynomial bases for gradient MC on the 1000-state random walk (Sutton & Barto, Figure 9.5).

Each basis is run at each order for many seeds, in parallel processes (``sweep`` from
``experiments.sweep_gradient_mc``). Defaults are the book's settings: orders 5, 10 and 20;
alpha = 1e-4 for polynomials and 5e-5 for Fourier; 5000 episodes; 30 seeds.

    python -m experiments.compare_bases
    python -m experiments.compare_bases --orders 5 10 --seeds 10 --episodes 2000

Outputs in --out-dir: errors.npz and learning_curves.png.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from env.plot_random_walk import SURFACE
from experiments.config import parse_args
from experiments.gradient_mc_random_walk import format_alpha
from experiments.sweep_gradient_mc import COLORS, Config, default_workers, plot_learning_curves, sweep

BASES = ("polynomial", "fourier")
NAMES = {"polynomial": "Polynomial", "fourier": "Fourier"}
LINESTYLES = {"polynomial": "--", "fourier": "-"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare Fourier and polynomial bases for gradient MC (Figure 9.5).")
    parser.add_argument("--orders", type=int, nargs="+", default=[5, 10, 20], help="basis orders (default: %(default)s)")
    parser.add_argument("--alpha-polynomial", type=float, default=1e-4, help="step size for polynomial bases (default: %(default)s)")
    parser.add_argument("--alpha-fourier", type=float, default=5e-5, help="step size for Fourier bases (default: %(default)s)")
    parser.add_argument("--seeds", type=int, default=30, help="runs per configuration, seeds 0..N-1 (default: %(default)s)")
    parser.add_argument("--episodes", type=int, default=5000, help="episodes per run (default: %(default)s)")
    parser.add_argument("--workers", type=int, default=default_workers(), help="worker processes (default: CPU count - 2 = %(default)s)")
    parser.add_argument("--out-dir", type=Path, default=Path("results/compare_bases"), help="output folder (default: %(default)s)")
    args = parse_args(parser, argv, "compare_bases.toml")
    if len(args.orders) > len(COLORS):
        parser.error(f"at most {len(COLORS)} orders, so each gets its own colour")

    orders = sorted(args.orders)
    alphas = {"polynomial": args.alpha_polynomial, "fourier": args.alpha_fourier}
    seeds = list(range(args.seeds))
    configs = [Config(basis, {"order": order}, alphas[basis]) for basis in BASES for order in orders]

    print(f"{len(configs) * len(seeds)} runs ({len(configs)} configurations x {len(seeds)} seeds, "
          f"{args.episodes:,} episodes each) on {args.workers} processes")
    start = time.perf_counter()
    errors = sweep(configs, seeds, args.episodes, args.workers)
    print(f"Finished in {time.perf_counter() - start:.1f} s")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_dir / "errors.npz", errors=errors, bases=[c.features for c in configs],
             orders=[c.params["order"] for c in configs], alphas=[c.alpha for c in configs],
             seeds=seeds, episodes=args.episodes)

    print("basis        order  alpha     final sqrt(VE)   mean sqrt(VE) over episodes")
    for i, c in enumerate(configs):
        print(f"{c.features:<12} {c.params['order']:>5}  {c.alpha:<8g}  {errors[i, :, -1].mean():.4f}           {errors[i].mean():.4f}")

    labels = [f"{NAMES[c.features]}, order {c.params['order']}" for c in configs]
    colors = [COLORS[orders.index(c.params["order"])] for c in configs]  # colour = order
    linestyles = [LINESTYLES[c.features] for c in configs]  # line style = basis
    subtitle = (f"α = {format_alpha(alphas['polynomial'])} polynomial, {format_alpha(alphas['fourier'])} Fourier · "
                f"{args.episodes:,} episodes · mean of {len(seeds)} seeds · 95% CI")
    fig, _ = plot_learning_curves(errors, labels, "Gradient MC: Fourier vs polynomial bases", subtitle,
                                  colors=colors, linestyles=linestyles)
    fig.savefig(args.out_dir / "learning_curves.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"Saved errors.npz and learning_curves.png to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
