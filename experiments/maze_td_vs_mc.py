"""Dyna Maze prediction: semi-gradient TD(0) vs gradient MC with 2D Fourier and polynomial bases.

The agent follows the equiprobable random policy in the maze of Example 8.1 (gamma = 0.95). Both
learners estimate v_pi with linear features over the cell's (column, row), scaled to [0, 1]^2.
Every (method, basis, order, seed) run goes to the process pool (``run_maze`` in
``experiments.runs``), and sqrt(VE) is recorded after every episode. A final comparison, so it
uses evaluation seeds 1000..1029, disjoint from the step-size study's seeds 0..29.

    python -m experiments.maze_td_vs_mc          # settings in configs/maze_td_vs_mc.toml

Outputs in out_dir: errors.npz, manifest.json and learning_curves.png (one panel per order, one
colour per method and basis).
"""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np

from env.maze import GAMMA
from experiments.config import EVALUATION_SEED_START, add_run_args, parse_args, seed_list
from experiments.metrics import initial_error
from experiments.parallel import sweep
from experiments.results import Clock, save_results
from experiments.runs import BASIS_NAMES, METHODS, MazeConfig, line_label, maze_truth, run_maze
from plotting.curves import RVE_LABEL, mean_and_ci
from plotting.style import COLORS, INK, INK_SECONDARY, SURFACE, format_seeds, save_figure, style_axes, style_legend

# Normalized step sizes (see run_maze) from a pilot study; configs/maze_td_vs_mc.toml repeats them.
DEFAULT_ALPHAS = {("mc", "polynomial"): 1e-4, ("mc", "fourier"): 3e-3,
                  ("td", "polynomial"): 3e-3, ("td", "fourier"): 3e-2}


def plot_maze_comparison(errors: np.ndarray, lines: list[tuple[str, str]], orders: list[int],
                         alphas: dict[tuple[str, str], float], episodes: int, seeds: list[int]):
    """One panel per order; in each, one line per (method, basis) with its own colour in every panel.

    ``errors[order, line, seed, episode]``.
    """
    fig, axes = plt.subplots(1, len(orders), figsize=(4.2 * len(orders) + 0.6, 4.6), sharey=True,
                             facecolor=SURFACE, squeeze=False)
    axes = axes[0]
    x = np.arange(1, episodes + 1)
    for p, (ax, order) in enumerate(zip(axes, orders)):
        for k, (method, basis) in enumerate(lines):
            mean, half = mean_and_ci(errors[p, k])
            ax.fill_between(x, mean - half, mean + half, color=COLORS[k], alpha=0.2, linewidth=0)
            ax.plot(x, mean, color=COLORS[k], linewidth=2,
                    label=f"{line_label(method, basis)} (α = {alphas[method, basis]:g})")
        ax.set_xlim(1, episodes)
        ax.set_ylim(bottom=0)
        ax.set_title(f"Order {order}  ·  {(order + 1) ** 2} features", loc="left", color=INK, fontsize=10)
        ax.set_xlabel("Episode", color=INK_SECONDARY)
        style_axes(ax)
    axes[0].set_ylabel(RVE_LABEL, color=INK_SECONDARY)

    fig.text(0.01, 0.97, "Dyna Maze, random policy: semi-gradient TD(0) vs gradient MC",
             color=INK, fontsize=12, va="top")
    fig.text(0.01, 0.91, f"γ = {GAMMA} · step size α / E_μ[xᵀx] · {episodes:,} episodes · "
                         f"mean of {format_seeds(seeds)} · 95% CI",
             color=INK_SECONDARY, fontsize=9, va="top")
    handles, labels = axes[0].get_legend_handles_labels()
    style_legend(fig.legend(handles, labels, frameon=False, loc="lower center", ncol=min(len(lines), 4), fontsize=9))
    fig.tight_layout(rect=(0, 0.1, 1, 0.88))
    return fig, axes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dyna Maze: semi-gradient TD(0) vs gradient MC with Fourier and polynomial bases.")
    parser.add_argument("--bases", nargs="+", choices=sorted(BASIS_NAMES), default=["polynomial", "fourier"], help="bases (default: %(default)s)")
    parser.add_argument("--orders", type=int, nargs="+", default=[5, 10, 20], help="basis orders, one panel each (default: %(default)s)")
    for (method, basis), alpha in DEFAULT_ALPHAS.items():
        parser.add_argument(f"--alpha-{method}-{basis}", type=float, default=alpha,
                            help=f"normalized step size for {line_label(method, basis)}; the agent uses "
                                 f"alpha / E_mu[x.x] (default: %(default)s)")
    add_run_args(parser, seed_start=EVALUATION_SEED_START, episodes=1000, out_dir="results/maze_td_vs_mc")
    args = parse_args(parser, argv, "maze_td_vs_mc.toml")

    lines = [(method, basis) for method in METHODS for basis in args.bases]
    orders = sorted(args.orders)
    alphas = {(m, b): getattr(args, f"alpha_{m}_{b}") for m, b in lines}
    seeds = seed_list(args)
    configs = [MazeConfig(m, b, order, alphas[m, b]) for order in orders for m, b in lines]

    print(f"{len(configs) * len(seeds)} runs ({len(configs)} configurations x {format_seeds(seeds)}, "
          f"{args.episodes:,} episodes each) on {args.workers} processes")
    v_true, mu = maze_truth()
    clock = Clock()
    errors = sweep(configs, seeds, args.episodes, args.workers, run_maze, v_true, mu)
    clock.stop()
    save_results(args.out_dir, "errors.npz",
                 dict(errors=errors, methods=[c.method for c in configs], bases=[c.basis for c in configs],
                      orders=[c.order for c in configs], alphas=[c.alpha for c in configs],
                      seeds=seeds, episodes=args.episodes),
                 args, experiment="maze_td_vs_mc", seeds=seeds, clock=clock)

    tail = max(1, args.episodes // 10)
    print(f"Final sqrt(VE) (mean over the last {tail} episodes and all seeds); sqrt(VE) of w = 0 is "
          f"{initial_error(v_true, mu):.4f}")
    print("method  basis        order  alpha     final sqrt(VE)")
    for c, e in zip(configs, errors):
        print(f"{c.method:<7} {c.basis:<12} {c.order:>5}  {c.alpha:<8.3g}  {e[:, -tail:].mean():.4f}")

    grid = errors.reshape(len(orders), len(lines), len(seeds), args.episodes)
    save_figure(plot_maze_comparison(grid, lines, orders, alphas, args.episodes, seeds)[0],
                args.out_dir / "learning_curves.png")
    print(f"Saved errors.npz, manifest.json and learning_curves.png to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
