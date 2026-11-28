"""Dyna Maze step-size study at one basis order: semi-gradient TD(0) and gradient MC, Fourier and polynomial.

For each (method, basis) line, every normalized step size on a log-spaced grid is run with every
seed on the process pool (``run_maze`` in ``experiments.runs``). As in
``experiments.step_size_study``, each worker returns two numbers per run:

- auc: mean sqrt(VE) over all episodes
- final: mean sqrt(VE) over the last 10% of episodes

The step size is normalized: the agent uses alpha / E_mu[x^T x] (see ``run_maze``). A tuning
study, so it uses seeds 0..29 (the final comparison uses 1000..1029).

    python -m experiments.maze_step_size_study      # settings in configs/maze_step_size_study.toml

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
from experiments.runs import BASIS_NAMES, METHODS, MazeConfig, line_label, maze_truth, run_maze
from plotting.curves import plot_sensitivity
from plotting.style import format_seeds, save_figure

XLABEL = r"Normalized step size $\alpha$ (agent uses $\alpha\,/\,\mathbb{E}_\mu[x^\top x]$; log scale)"


def plot_maze_sensitivity(results: dict[str, np.ndarray], alphas: np.ndarray, lines: list[tuple[str, str]],
                          order: int, episodes: int, seeds: list[int]) -> dict[str, plt.Figure]:
    """One figure per metric ("auc", "final"); ``results[metric][line, alpha, seed]``."""
    labels = [line_label(m, b) for m, b in lines]
    subtitle = (f"Order {order} ({(order + 1) ** 2} features) · {len(alphas)} step sizes, {per_decade(alphas)} per decade · "
                f"{episodes:,} episodes · mean of {format_seeds(seeds)} · 95% CI")
    error_0 = initial_error(*maze_truth())
    return {metric: plot_sensitivity(results[metric], alphas, labels, ylabel, subtitle, error_0,
                                     title="Dyna Maze step-size sensitivity: TD(0) vs gradient MC",
                                     xlabel=XLABEL, legend_loc="below")[0]
            for metric, ylabel in METRICS.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dyna Maze step-size study at one order: TD(0) vs gradient MC.")
    parser.add_argument("--bases", nargs="+", choices=sorted(BASIS_NAMES), default=["polynomial", "fourier"], help="bases (default: %(default)s)")
    parser.add_argument("--order", type=int, default=20, help="basis order; (order + 1)^2 features (default: %(default)s)")
    parser.add_argument("--alpha-min", type=float, default=3e-5, help="smallest normalized step size (default: %(default)s)")
    parser.add_argument("--alpha-max", type=float, default=0.3, help="largest normalized step size (default: %(default)s)")
    parser.add_argument("--alphas-per-decade", type=int, default=10, help="grid points per factor of 10 (default: %(default)s)")
    add_run_args(parser, seed_start=TUNING_SEED_START, episodes=1000, out_dir="results/maze_step_size_study")
    args = parse_args(parser, argv, "maze_step_size_study.toml")

    lines = [(method, basis) for method in METHODS for basis in args.bases]
    alphas = log_grid(args.alpha_min, args.alpha_max, args.alphas_per_decade)
    seeds = seed_list(args)
    configs = [MazeConfig(m, b, args.order, float(a)) for m, b in lines for a in alphas]

    print(f"{len(configs) * len(seeds)} runs ({len(lines)} lines x {len(alphas)} step sizes x {format_seeds(seeds)}, "
          f"order {args.order}, {args.episodes:,} episodes each) on {args.workers} processes")
    clock = Clock()
    summary = sweep(configs, seeds, args.episodes, args.workers, run_maze, *maze_truth(), summarize=auc_and_final)
    clock.stop()

    results = split_summary(summary, len(lines), len(alphas))
    save_results(args.out_dir, "results.npz",
                 dict(**results, alphas=alphas, methods=[m for m, _ in lines], bases=[b for _, b in lines],
                      order=args.order, seeds=seeds, episodes=args.episodes),
                 args, experiment="maze_step_size_study", seeds=seeds, clock=clock)

    print("method  basis        best alpha (auc)  mean sqrt(VE)   best alpha (final)  final sqrt(VE)")
    for (method, basis), (a_auc, auc, a_final, final) in zip(lines, best_step_sizes(results, alphas)):
        print(f"{method:<7} {basis:<12} {a_auc:<16.3g}  {auc:.4f}          {a_final:<18.3g}  {final:.4f}")

    for metric, fig in plot_maze_sensitivity(results, alphas, lines, args.order, args.episodes, seeds).items():
        save_figure(fig, args.out_dir / f"step_size_{metric}.png")
    print(f"Saved results.npz, manifest.json, step_size_auc.png and step_size_final.png to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
