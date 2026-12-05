from __future__ import annotations

import argparse

import numpy as np

from experiments.config import EVALUATION_SEED_START, add_run_args, parse_args, seed_list
from experiments.metrics import initial_error
from experiments.parallel import sweep
from experiments.results import Clock, save_results
from experiments.runs import BASIS_NAMES, MazeConfig, basis_label, maze_truth, run_maze
from plotting.curves import plot_learning_curves
from plotting.style import COLORS, format_alpha, format_seeds, save_figure, style_legend

# Normalized step sizes (see run_maze), the best of a 1000-episode pilot of the maze step-size study at
# order 20; configs/maze_compare_bases.toml repeats them.
DEFAULT_ALPHAS = {"polynomial": 4.75e-3, "fourier": 2.38e-2}


def scientific(alpha: float) -> str:
    """0.00189 becomes 1.89×10⁻³ (matplotlib mathtext), so step sizes in one legend share a format."""
    mantissa, exponent = f"{alpha:.2e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return rf"${mantissa}\times10^{{{int(exponent)}}}$"


def plot_maze_comparison(errors: np.ndarray, configs: list[MazeConfig], episodes: int, seeds: list[int]):
    """Learning curves drawn exactly like the random walk's (``plot_learning_curves``).

    ``errors[config, seed, episode]``, one row per config in any order. Lines are drawn basis first,
    then by order, as in the random-walk figures, so each (basis, order) gets the same colour there and here.
    """
    bases = list(dict.fromkeys(c.basis for c in configs))
    lines = sorted(range(len(configs)), key=lambda i: (bases.index(configs[i].basis), configs[i].order))
    labels = [basis_label(configs[i].basis, configs[i].order) for i in lines]
    alphas = {c.basis: c.alpha for c in configs}
    if all(c.alpha == alphas[c.basis] for c in configs):  # one step size per basis: name it in the subtitle
        step_sizes = "α = " + ", ".join(f"{format_alpha(alphas[b])} {BASIS_NAMES[b]}" for b in bases)  # normalized, see run_maze
    else:  # the step size varies with order: name it in each line's label
        labels = [f"{label}, α = {scientific(configs[i].alpha)}" for label, i in zip(labels, lines)]
        step_sizes = "α per basis and order"
    subtitle = f"{step_sizes} · {episodes:,} episodes · mean of {format_seeds(seeds)} · 95% CI"
    fig, ax = plot_learning_curves(errors[lines], labels, "Maze, semi-gradient TD(0): Fourier vs polynomial bases",
                                   subtitle)
    # The maze curves fill the plot, so no corner is free for the legend: add headroom above the
    # highest curve and put the legend there in two columns (one per basis).
    ax.set_ylim(0, 1.3 * errors.mean(axis=1).max())
    compact = dict(fontsize=8.5, handlelength=1.5, columnspacing=1.0) if step_sizes == "α per basis and order" else {}
    style_legend(ax.legend(frameon=False, loc="upper right", ncol=len(bases), **compact))  # labels with α are long
    return fig, ax


def step_size_per_order(parser: argparse.ArgumentParser, value, orders: list[int], basis: str) -> dict[int, float]:
    """``{order: alpha}`` from one step size (every order) or a list with one per order (config or command line)."""
    values = [float(v) for v in value] if isinstance(value, list) else [float(value)]
    if len(values) == 1:
        values *= len(orders)
    if len(values) != len(orders):
        parser.error(f"alpha_{basis} needs 1 value or {len(orders)} (one per order {orders}), got {len(values)}")
    return dict(zip(orders, values))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Maze: semi-gradient TD(0) with Fourier and polynomial bases.")
    parser.add_argument("--bases", nargs="+", choices=sorted(BASIS_NAMES), default=["polynomial", "fourier"], help="bases (default: %(default)s)")
    parser.add_argument("--orders", type=int, nargs="+", default=[5, 10, 20],
                        help="basis orders (default: %(default)s)")
    for basis, alpha in DEFAULT_ALPHAS.items():
        parser.add_argument(f"--alpha-{basis}", type=float, nargs="+", default=alpha,
                            help=f"normalized step size for the {BASIS_NAMES[basis]} basis: one value for every "
                                 f"order, or one per order, in the order of --orders; the agent uses "
                                 f"alpha / E_mu[x.x] (default: %(default)s)")
    add_run_args(parser, seed_start=EVALUATION_SEED_START, episodes=5000, out_dir="results/maze_compare_bases")
    args = parse_args(parser, argv, "maze_compare_bases.toml")
    if len(args.bases) * len(args.orders) > len(COLORS):
        parser.error(f"at most {len(COLORS)} (basis, order) lines, so each gets its own colour")

    bases = args.bases
    orders = sorted(args.orders)
    alphas = {b: step_size_per_order(parser, getattr(args, f"alpha_{b}"), args.orders, b) for b in bases}
    seeds = seed_list(args)
    configs = [MazeConfig(b, order, alphas[b][order]) for order in orders for b in bases]

    print(f"{len(configs) * len(seeds)} runs ({len(configs)} configurations x {format_seeds(seeds)}, "
          f"{args.episodes:,} episodes each) on {args.workers} processes")
    v_true, mu = maze_truth()
    clock = Clock()
    errors = sweep(configs, seeds, args.episodes, args.workers, run_maze, v_true, mu)
    clock.stop()
    save_results(args.out_dir, "errors.npz",
                 dict(errors=errors, bases=[c.basis for c in configs], orders=[c.order for c in configs],
                      alphas=[c.alpha for c in configs], seeds=seeds, episodes=args.episodes),
                 args, experiment="maze_compare_bases", seeds=seeds, clock=clock)

    tail = max(1, args.episodes // 10)
    print(f"Final sqrt(VE) (mean over the last {tail} episodes and all seeds); sqrt(VE) of w = 0 is "
          f"{initial_error(v_true, mu):.4f}")
    print("basis        order  alpha     final sqrt(VE)")
    for c, e in zip(configs, errors):
        print(f"{c.basis:<12} {c.order:>5}  {c.alpha:<8.3g}  {e[:, -tail:].mean():.4f}")

    save_figure(plot_maze_comparison(errors, configs, args.episodes, seeds)[0],
                args.out_dir / "learning_curves.png")
    print(f"Saved errors.npz, manifest.json and learning_curves.png to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
