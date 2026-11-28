"""Fourier vs polynomial bases for gradient MC on the 1000-state random walk (Sutton & Barto, Figure 9.5).

Each basis is run at each order for many seeds, in parallel processes. Defaults are the book's
settings: orders 5, 10 and 20; alpha = 1e-4 for polynomials and 5e-5 for Fourier; 5000 episodes;
30 seeds. A final comparison, so it uses evaluation seeds 1000..1029, disjoint from the step-size
studies' seeds 0..29.

    python -m experiments.compare_bases
    python -m experiments.compare_bases --orders 5 10 --seeds 10 --episodes 2000

Outputs in --out-dir: errors.npz, manifest.json and learning_curves.png.
"""

from __future__ import annotations

import argparse

import numpy as np

from experiments.config import EVALUATION_SEED_START, add_run_args, parse_args, seed_list
from experiments.parallel import sweep
from experiments.results import Clock, save_results
from experiments.runs import WalkConfig, basis_label, run_random_walk, walk_truth
from plotting.curves import plot_learning_curves
from plotting.style import COLORS, format_alpha, format_seeds, save_figure

BASES = ("polynomial", "fourier")
MAX_ORDERS = len(COLORS) // len(BASES)  # every (basis, order) line gets its own colour


def plot_comparison(errors: np.ndarray, configs: list[WalkConfig], episodes: int, seeds: list[int]):
    """Learning curves with one colour per (basis, order), in the fixed categorical order."""
    labels = [basis_label(c.features, c.params["order"]) for c in configs]
    alphas = {c.features: c.alpha for c in configs}
    subtitle = (f"α = {format_alpha(alphas['polynomial'])} polynomial, {format_alpha(alphas['fourier'])} Fourier · "
                f"{episodes:,} episodes · mean of {format_seeds(seeds)} · 95% CI")
    return plot_learning_curves(errors, labels, "Gradient MC: Fourier vs polynomial bases", subtitle,
                                colors=COLORS[: len(configs)])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare Fourier and polynomial bases for gradient MC (Figure 9.5).")
    parser.add_argument("--orders", type=int, nargs="+", default=[5, 10, 20], help="basis orders (default: %(default)s)")
    parser.add_argument("--alpha-polynomial", type=float, default=1e-4, help="step size for polynomial bases (default: %(default)s)")
    parser.add_argument("--alpha-fourier", type=float, default=5e-5, help="step size for Fourier bases (default: %(default)s)")
    add_run_args(parser, seed_start=EVALUATION_SEED_START, episodes=5000, out_dir="results/compare_bases")
    args = parse_args(parser, argv, "compare_bases.toml")
    if len(args.orders) > MAX_ORDERS:
        parser.error(f"at most {MAX_ORDERS} orders, so each of the {len(BASES)} x orders lines gets its own colour")

    orders = sorted(args.orders)
    alphas = {"polynomial": args.alpha_polynomial, "fourier": args.alpha_fourier}
    seeds = seed_list(args)
    configs = [WalkConfig(basis, {"order": order}, alphas[basis]) for basis in BASES for order in orders]

    print(f"{len(configs) * len(seeds)} runs ({len(configs)} configurations x {format_seeds(seeds)}, "
          f"{args.episodes:,} episodes each) on {args.workers} processes")
    clock = Clock()
    errors = sweep(configs, seeds, args.episodes, args.workers, run_random_walk, *walk_truth())
    clock.stop()
    save_results(args.out_dir, "errors.npz",
                 dict(errors=errors, bases=[c.features for c in configs], orders=[c.params["order"] for c in configs],
                      alphas=[c.alpha for c in configs], seeds=seeds, episodes=args.episodes),
                 args, experiment="compare_bases", seeds=seeds, clock=clock)

    print("basis        order  alpha     final sqrt(VE)   mean sqrt(VE) over episodes")
    for i, c in enumerate(configs):
        print(f"{c.features:<12} {c.params['order']:>5}  {c.alpha:<8g}  {errors[i, :, -1].mean():.4f}           "
              f"{errors[i].mean():.4f}")

    save_figure(plot_comparison(errors, configs, args.episodes, seeds)[0], args.out_dir / "learning_curves.png")
    print(f"Saved errors.npz, manifest.json and learning_curves.png to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
