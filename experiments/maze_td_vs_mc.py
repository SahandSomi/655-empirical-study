from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from env.maze import GAMMA
from experiments.config import EVALUATION_SEED_START, add_run_args, parse_args, seed_list
from experiments.metrics import initial_error
from experiments.parallel import sweep
from experiments.results import Clock, save_results
from experiments.runs import BASIS_NAMES, METHODS, MazeConfig, line_label, maze_truth, run_maze
from plotting.curves import RVE_LABEL, mean_and_ci
from plotting.style import (COLORS, INK_SECONDARY, SURFACE, add_titles, format_seeds, save_figure, style_axes,
                            style_legend)

# Normalized step sizes (see run_maze), the best of the maze step-size study; configs/maze_td_vs_mc.toml repeats them.
DEFAULT_ALPHAS = {("mc", "polynomial"): 1.5e-4, ("mc", "fourier"): 1.89e-3,
                  ("td", "polynomial"): 4.75e-3, ("td", "fourier"): 2.38e-2}
ORDER_STYLES = ("-", "--", ":")  # one line style per order, lowest order first


def plot_maze_comparison(errors: np.ndarray, lines: list[tuple[str, str]], orders: list[int],
                         alphas: dict[tuple[str, str], float], episodes: int, seeds: list[int]):
    """Every curve on one chart: colour = (method, basis), line style = order.

    ``errors[order, line, seed, episode]``. The y-axis is logarithmic: every curve starts at the
    error of w = 0 and they end an order of magnitude apart, which a linear axis squashes together.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.4), facecolor=SURFACE)
    x = np.arange(1, episodes + 1)
    lowest, highest = np.inf, 0.0
    for p, style in enumerate(ORDER_STYLES[: len(orders)]):
        for k in range(len(lines)):
            mean, half = mean_and_ci(errors[p, k])
            ax.fill_between(x, mean - half, mean + half, color=COLORS[k], alpha=0.15, linewidth=0)
            ax.plot(x, mean, color=COLORS[k], linestyle=style, linewidth=1.8)
            lowest, highest = min(lowest, np.nanmin(mean)), max(highest, np.nanmax(mean))
    ax.set_xlim(1, episodes)
    ax.set_yscale("log")
    # Range set by the mean curves: on a log axis, a band reaching towards 0 would otherwise stretch it.
    ax.set_ylim(lowest / 1.25, highest * 1.25)
    ax.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Episode", color=INK_SECONDARY)
    ax.set_ylabel(RVE_LABEL + " (log scale)", color=INK_SECONDARY)
    style_axes(ax)
    add_titles(ax, "Dyna Maze, random policy: semi-gradient TD(0) vs gradient MC",
               f"γ = {GAMMA} · step size α / E_μ[xᵀx] · {episodes:,} episodes · mean of {format_seeds(seeds)} · 95% CI")

    # Two small legends instead of one entry per curve: colour names the line, style names the order.
    colour_key = [Line2D([], [], color=COLORS[k], linewidth=2, label=f"{line_label(m, b)} (α = {alphas[m, b]:g})")
                  for k, (m, b) in enumerate(lines)]
    order_key = [Line2D([], [], color=INK_SECONDARY, linestyle=style, linewidth=1.8,
                        label=f"Order {order} ({(order + 1) ** 2} features)")
                 for order, style in zip(orders, ORDER_STYLES)]
    style_legend(fig.legend(handles=colour_key, frameon=False, loc="lower left", bbox_to_anchor=(0.06, 0.0), fontsize=9))
    style_legend(fig.legend(handles=order_key, frameon=False, loc="lower right", bbox_to_anchor=(0.98, 0.0), fontsize=9))
    fig.tight_layout(rect=(0, 0.16, 1, 1))
    return fig, ax


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Dyna Maze: semi-gradient TD(0) vs gradient MC with Fourier and polynomial bases.")
    parser.add_argument("--bases", nargs="+", choices=sorted(BASIS_NAMES), default=["polynomial", "fourier"], help="bases (default: %(default)s)")
    parser.add_argument("--orders", type=int, nargs="+", default=[5, 10, 20],
                        help=f"basis orders, one line style each, up to {len(ORDER_STYLES)} (default: %(default)s)")
    for (method, basis), alpha in DEFAULT_ALPHAS.items():
        parser.add_argument(f"--alpha-{method}-{basis}", type=float, default=alpha,
                            help=f"normalized step size for {line_label(method, basis)}; the agent uses "
                                 f"alpha / E_mu[x.x] (default: %(default)s)")
    add_run_args(parser, seed_start=EVALUATION_SEED_START, episodes=1000, out_dir="results/maze_td_vs_mc")
    args = parse_args(parser, argv, "maze_td_vs_mc.toml")
    if len(args.orders) > len(ORDER_STYLES):
        parser.error(f"at most {len(ORDER_STYLES)} orders, so each gets its own line style")

    lines =[(method, basis) for method in METHODS for basis in args.bases]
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
