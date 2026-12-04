from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from experiments.config import TUNING_SEED_START, add_run_args, parse_args, seed_list
from experiments.metrics import (METRICS, PLOTTED_METRICS, auc_and_final, best_step_sizes, initial_error, log_grid, per_decade,
                                 split_summary)
from experiments.parallel import sweep
from experiments.results import Clock, save_results
from experiments.runs import BASIS_NAMES, MazeConfig, basis_label, maze_truth, run_maze
from plotting.curves import plot_sensitivity
from plotting.style import COLORS, format_seeds, save_figure

XLABEL = r"Normalized step size $\alpha$ (log scale)"  # the agent uses alpha / E_mu[x.x]
# Legend in two small columns (one per basis), its top-right corner at 69% of the plot's width: in the
# empty space above the curves, left of the polynomial lines rising at large step sizes.
LEGEND = dict(bbox_to_anchor=(0.69, 1.0), ncol=2, fontsize=8.5, columnspacing=1.0, handlelength=1.5)


def plot_maze_sensitivity(results: dict[str, np.ndarray], alphas: np.ndarray, lines: list[tuple[str, int]],
                          episodes: int, seeds: list[int]) -> dict[str, plt.Figure]:
    """One figure per plotted metric (``PLOTTED_METRICS``); ``results[metric][line, alpha, seed]``, lines are (basis, order)."""
    labels = [basis_label(basis, order) for basis, order in lines]
    subtitle = (f"{len(alphas)} step sizes, {per_decade(alphas)} per decade · "
                f"{episodes:,} episodes · mean of {format_seeds(seeds)} · 95% CI")
    error_0 = initial_error(*maze_truth())
    return {metric: plot_sensitivity(results[metric], alphas, labels, METRICS[metric], subtitle, error_0,
                                     title="Dyna Maze step-size sensitivity: semi-gradient TD(0)",
                                     xlabel=XLABEL, legend=LEGEND)[0]
            for metric in PLOTTED_METRICS}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dyna Maze step-size study for every basis and order: semi-gradient TD(0).")
    parser.add_argument("--bases", nargs="+", choices=sorted(BASIS_NAMES), default=["polynomial", "fourier"], help="bases (default: %(default)s)")
    parser.add_argument("--orders", type=int, nargs="+", default=[5, 10, 20],
                        help="basis orders; (order + 1)^2 features each (default: %(default)s)")
    parser.add_argument("--alpha-min", type=float, default=3e-5, help="smallest normalized step size (default: %(default)s)")
    parser.add_argument("--alpha-max", type=float, default=0.3, help="largest normalized step size (default: %(default)s)")
    parser.add_argument("--alphas-per-decade", type=int, default=10, help="grid points per factor of 10 (default: %(default)s)")
    add_run_args(parser, seed_start=TUNING_SEED_START, episodes=1000, out_dir="results/maze_step_size_study")
    args = parse_args(parser, argv, "maze_step_size_study.toml")

    lines = [(basis, order) for basis in args.bases for order in sorted(args.orders)]
    if len(lines) > len(COLORS):
        parser.error(f"at most {len(COLORS)} (basis, order) lines, so each gets its own colour")
    alphas = log_grid(args.alpha_min, args.alpha_max, args.alphas_per_decade)
    seeds = seed_list(args)
    configs = [MazeConfig(basis, order, float(alpha)) for basis, order in lines for alpha in alphas]

    print(f"{len(configs) * len(seeds)} runs ({len(lines)} feature maps x {len(alphas)} step sizes x "
          f"{format_seeds(seeds)}, {args.episodes:,} episodes each) on {args.workers} processes")
    clock = Clock()
    summary = sweep(configs, seeds, args.episodes, args.workers, run_maze, *maze_truth(), summarize=auc_and_final)
    clock.stop()

    results = split_summary(summary, len(lines), len(alphas))
    save_results(args.out_dir, "results.npz",
                 dict(**results, alphas=alphas, bases=[b for b, _ in lines], orders=[o for _, o in lines],
                      seeds=seeds, episodes=args.episodes),
                 args, experiment="maze_step_size_study", seeds=seeds, clock=clock)

    print("basis        order  best alpha (auc)  mean sqrt(VE)   best alpha (final)  final sqrt(VE)")
    for (basis, order), (a_auc, auc, a_final, final) in zip(lines, best_step_sizes(results, alphas)):
        print(f"{basis:<12} {order:>5}  {a_auc:<16.3g}  {auc:.4f}          {a_final:<18.3g}  {final:.4f}")

    for metric, fig in plot_maze_sensitivity(results, alphas, lines, args.episodes, seeds).items():
        save_figure(fig, args.out_dir / f"step_size_{metric}.png")
    print(f"Saved results.npz, manifest.json, step_size_auc.png to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
