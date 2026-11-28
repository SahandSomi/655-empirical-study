"""Step-size study for every basis and order: mean sqrt(VE) against a log-spaced grid of step sizes.

Every (basis, order, step size, seed) run goes to a pool of parallel processes. Each worker
returns two numbers per run instead of the whole learning curve:

- auc: mean sqrt(VE) over all episodes (area under the learning curve: rewards learning fast and well)
- final: mean sqrt(VE) over the last 10% of episodes (where the run ended up)

A tuning study, so it uses seeds 0..29 (the final comparisons use 1000..1029).

    python -m experiments.step_size_study          # settings in configs/step_size_study.toml

Outputs in out_dir: results.npz, manifest.json, step_size_auc.png, step_size_final.png.
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from experiments.config import TUNING_SEED_START, add_run_args, parse_args, seed_list
from experiments.metrics import (METRICS, auc_and_final, best_step_sizes, initial_error, log_grid, per_decade,
                                 split_summary)
from experiments.parallel import sweep
from experiments.results import Clock, save_results
from experiments.runs import BASIS_NAMES, WalkConfig, basis_label, run_random_walk, walk_truth
from plotting.curves import plot_sensitivity
from plotting.style import COLORS, format_seeds, save_figure


def plot_walk_sensitivity(results: dict[str, np.ndarray], alphas: np.ndarray, lines: list[tuple[str, int]],
                          episodes: int, seeds: list[int]) -> dict[str, plt.Figure]:
    """One figure per metric ("auc", "final"); ``results[metric][line, alpha, seed]``, lines are (basis, order)."""
    subtitle = (f"{len(alphas)} step sizes, {per_decade(alphas)} per decade · {episodes:,} episodes · "
                f"mean of {format_seeds(seeds)} · 95% CI")
    labels = [basis_label(basis, order) for basis, order in lines]
    error_0 = initial_error(*walk_truth())
    return {metric: plot_sensitivity(results[metric], alphas, labels, ylabel, subtitle, error_0)[0]
            for metric, ylabel in METRICS.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Step-size study for every basis and order (log-spaced alpha grid).")
    parser.add_argument("--bases", nargs="+", choices=sorted(BASIS_NAMES), default=["polynomial", "fourier"], help="bases (default: %(default)s)")
    parser.add_argument("--orders", type=int, nargs="+", default=[5, 10, 20], help="basis orders (default: %(default)s)")
    parser.add_argument("--alpha-min", type=float, default=1e-5, help="smallest step size (default: %(default)s)")
    parser.add_argument("--alpha-max", type=float, default=1e-3, help="largest step size (default: %(default)s)")
    parser.add_argument("--alphas-per-decade", type=int, default=10, help="grid points per factor of 10 (default: %(default)s)")
    add_run_args(parser, seed_start=TUNING_SEED_START, episodes=5000, out_dir="results/step_size_study")
    args = parse_args(parser, argv, "step_size_study.toml")

    lines = [(basis, order) for basis in args.bases for order in sorted(args.orders)]
    if len(lines) > len(COLORS):
        parser.error(f"at most {len(COLORS)} (basis, order) lines, so each gets its own colour")
    alphas = log_grid(args.alpha_min, args.alpha_max, args.alphas_per_decade)
    seeds = seed_list(args)
    configs = [WalkConfig(basis, {"order": order}, float(alpha)) for basis, order in lines for alpha in alphas]

    print(f"{len(configs) * len(seeds)} runs ({len(lines)} feature maps x {len(alphas)} step sizes x "
          f"{format_seeds(seeds)}, {args.episodes:,} episodes each) on {args.workers} processes")
    clock = Clock()
    summary = sweep(configs, seeds, args.episodes, args.workers, run_random_walk, *walk_truth(), summarize=auc_and_final)
    clock.stop()

    results = split_summary(summary, len(lines), len(alphas))
    save_results(args.out_dir, "results.npz",
                 dict(**results, alphas=alphas, bases=[b for b, _ in lines], orders=[o for _, o in lines],
                      seeds=seeds, episodes=args.episodes),
                 args, experiment="step_size_study", seeds=seeds, clock=clock)

    print("basis        order  best alpha (auc)  mean sqrt(VE)   best alpha (final)  final sqrt(VE)")
    for (basis, order), (a_auc, auc, a_final, final) in zip(lines, best_step_sizes(results, alphas)):
        print(f"{basis:<12} {order:>5}  {a_auc:<16.3g}  {auc:.4f}          {a_final:<18.3g}  {final:.4f}")

    for metric, fig in plot_walk_sensitivity(results, alphas, lines, args.episodes, seeds).items():
        save_figure(fig, args.out_dir / f"step_size_{metric}.png")
    print(f"Saved results.npz, manifest.json, step_size_auc.png and step_size_final.png to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
