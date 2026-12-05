"""Redraw every figure from saved results, without rerunning any experiment.

    python -m experiments.make_figures        (or: make figures)

Each figure is saved twice: as a PDF in report/figures/ (for report.tex) and as the PNG the experiment
script itself writes, next to its results file (for example results/compare_bases/learning_curves.png).
The two true-value figures need no results; their PNGs go to results/figures/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # files only; no window

import numpy as np

from env import maze, random_walk
from env.plot_maze import plot_maze
from env.plot_random_walk import plot_true_values
from experiments.compare_bases import plot_comparison
from experiments.maze_compare_bases import plot_maze_comparison
from experiments.maze_step_size_study import plot_maze_sensitivity
from experiments.metrics import PLOTTED_METRICS
from experiments.runs import MazeConfig, WalkConfig
from experiments.step_size_study import plot_walk_sensitivity
from plotting.style import save_figure


def save(fig, pdf: Path, png: Path) -> None:
    """Save ``fig`` as the report PDF and as the experiment's PNG (the same settings the experiment script uses)."""
    png.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, png, close=False)
    save_figure(fig, pdf, dpi="figure", bbox_inches="tight")
    print(f"Saved {pdf} and {png}")


def learning_curves(npz_path: Path, pdf: Path) -> None:
    data = np.load(npz_path)
    configs = [WalkConfig(str(b), {"order": int(o)}, float(a))
               for b, o, a in zip(data["bases"], data["orders"], data["alphas"])]
    fig, _ = plot_comparison(data["errors"], configs, int(data["episodes"]), data["seeds"])
    save(fig, pdf, npz_path.parent / "learning_curves.png")


def maze_learning_curves(npz_path: Path, pdf: Path) -> None:
    data = np.load(npz_path)
    configs = [MazeConfig(str(b), int(o), float(a)) for b, o, a in zip(data["bases"], data["orders"], data["alphas"])]
    fig, _ = plot_maze_comparison(data["errors"], configs, int(data["episodes"]), data["seeds"])
    save(fig, pdf, npz_path.parent / "learning_curves.png")


def step_size(npz_path: Path, pdf: Path, plot=plot_walk_sensitivity) -> None:
    """``pdf`` holds a ``{metric}`` placeholder, one figure per plotted metric."""
    data = np.load(npz_path)
    lines = [(str(b), int(o)) for b, o in zip(data["bases"], data["orders"])]
    results = {metric: data[metric] for metric in PLOTTED_METRICS}
    figs = plot(results, data["alphas"], lines, int(data["episodes"]), data["seeds"])
    for metric, fig in figs.items():
        save(fig, Path(str(pdf).format(metric=metric)), npz_path.parent / f"step_size_{metric}.png")


def maze_step_size(npz_path: Path, pdf: Path) -> None:
    step_size(npz_path, pdf, plot=plot_maze_sensitivity)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw every figure (report PDFs and result PNGs) from saved results.")
    parser.add_argument("--compare-bases", type=Path, default=Path("results/compare_bases/errors.npz"),
                        help="output of experiments.compare_bases (default: %(default)s)")
    parser.add_argument("--compare-bases-tuned", type=Path, default=Path("results/compare_bases_tuned/errors.npz"),
                        help="output of experiments.compare_bases with configs/compare_bases_tuned.toml (default: %(default)s)")
    parser.add_argument("--step-size-study", type=Path, default=Path("results/step_size_study/results.npz"),
                        help="output of experiments.step_size_study (default: %(default)s)")
    parser.add_argument("--maze", type=Path, default=Path("results/maze_compare_bases/errors.npz"),
                        help="output of experiments.maze_compare_bases (default: %(default)s)")
    parser.add_argument("--maze-tuned", type=Path, default=Path("results/maze_compare_bases_tuned/errors.npz"),
                        help="output of experiments.maze_compare_bases with configs/maze_compare_bases_tuned.toml "
                             "(default: %(default)s)")
    parser.add_argument("--maze-step-size", type=Path, default=Path("results/maze_step_size_study/results.npz"),
                        help="output of experiments.maze_step_size_study (default: %(default)s)")
    parser.add_argument("--out-dir", type=Path, default=Path("report/figures"),
                        help="folder for the report PDFs (default: %(default)s)")
    parser.add_argument("--png-dir", type=Path, default=Path("results/figures"),
                        help="folder for the two true-value PNGs (default: %(default)s)")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir
    for draw, path, pdf, script in [
        (learning_curves, args.compare_bases, out / "learning_curves.pdf", "compare_bases"),
        (learning_curves, args.compare_bases_tuned, out / "learning_curves_tuned.pdf",
         "compare_bases --config configs/compare_bases_tuned.toml"),
        (step_size, args.step_size_study, out / "step_size_{metric}.pdf", "step_size_study"),
        (maze_learning_curves, args.maze, out / "maze_learning_curves.pdf", "maze_compare_bases"),
        (maze_learning_curves, args.maze_tuned, out / "maze_learning_curves_tuned.pdf",
         "maze_compare_bases --config configs/maze_compare_bases_tuned.toml"),
        (maze_step_size, args.maze_step_size, out / "maze_step_size_{metric}.pdf", "maze_step_size_study"),
    ]:
        if path.exists():
            draw(path, pdf)
        else:
            print(f"Skipped {path}: not found (run python -m experiments.{script} first)")

    fig, _ = plot_true_values(random_walk.true_values(), start_state=random_walk.N_STATES // 2)
    save(fig, out / "random_walk_true_value.pdf", args.png_dir / "random_walk_true_value.png")
    fig, _ = plot_maze(maze.true_values(), maze.state_distribution())
    save(fig, out / "maze_true_value.pdf", args.png_dir / "maze_true_value.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
