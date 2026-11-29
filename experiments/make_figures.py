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
from experiments.maze_step_size_study import plot_maze_sensitivity
from experiments.maze_td_vs_mc import plot_maze_comparison
from experiments.runs import WalkConfig
from experiments.step_size_study import plot_walk_sensitivity
from plotting.style import save_figure


def save(fig, path: Path) -> None:
    save_figure(fig, path, dpi="figure", bbox_inches="tight")
    print(f"Saved {path}")


def learning_curves(npz_path: Path, out_dir: Path, name: str = "learning_curves.pdf") -> None:
    data = np.load(npz_path)
    configs = [WalkConfig(str(b), {"order": int(o)}, float(a))
               for b, o, a in zip(data["bases"], data["orders"], data["alphas"])]
    fig, _ = plot_comparison(data["errors"], configs, int(data["episodes"]), data["seeds"])
    save(fig, out_dir / name)


def learning_curves_tuned(npz_path: Path, out_dir: Path) -> None:
    learning_curves(npz_path, out_dir, "learning_curves_tuned.pdf")


def step_size(npz_path: Path, out_dir: Path) -> None:
    data = np.load(npz_path)
    lines = [(str(b), int(o)) for b, o in zip(data["bases"], data["orders"])]
    results = {"auc": data["auc"], "final": data["final"]}
    figs = plot_walk_sensitivity(results, data["alphas"], lines, int(data["episodes"]), data["seeds"])
    for metric, fig in figs.items():
        save(fig, out_dir / f"step_size_{metric}.pdf")


def random_walk_true_value(out_dir: Path) -> None:
    fig, _ = plot_true_values(random_walk.true_values(), start_state=random_walk.N_STATES // 2)
    save(fig, out_dir / "random_walk_true_value.pdf")


def maze_true_value(out_dir: Path) -> None:
    fig, _ = plot_maze(maze.true_values(), maze.state_distribution())
    save(fig, out_dir / "maze_true_value.pdf")


def maze_learning_curves(npz_path: Path, out_dir: Path) -> None:
    data = np.load(npz_path)
    errors = data["errors"]  # (config, seed, episode), configs ordered (order, line)
    orders = list(dict.fromkeys(int(o) for o in data["orders"]))
    n_lines = len(errors) // len(orders)
    lines = [(str(m), str(b)) for m, b in zip(data["methods"][:n_lines], data["bases"][:n_lines])]
    alphas = {line: float(a) for line, a in zip(lines, data["alphas"][:n_lines])}
    episodes, n_seeds = int(data["episodes"]), errors.shape[1]
    grid = errors.reshape(len(orders), n_lines, n_seeds, episodes)
    fig, _ = plot_maze_comparison(grid, lines, orders, alphas, episodes, data["seeds"])
    save(fig, out_dir / "maze_learning_curves.pdf")


def maze_step_size(npz_path: Path, out_dir: Path) -> None:
    data = np.load(npz_path)
    lines = [(str(m), str(b)) for m, b in zip(data["methods"], data["bases"])]
    results = {"auc": data["auc"], "final": data["final"]}
    figs = plot_maze_sensitivity(results, data["alphas"], lines, int(data["order"]), int(data["episodes"]), data["seeds"])
    for metric, fig in figs.items():
        save(fig, out_dir / f"maze_step_size_{metric}.pdf")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Redraw the report's figures as PDFs from saved results.")
    parser.add_argument("--compare-bases", type=Path, default=Path("results/compare_bases/errors.npz"),
                        help="output of experiments.compare_bases (default: %(default)s)")
    parser.add_argument("--compare-bases-tuned", type=Path, default=Path("results/compare_bases_tuned/errors.npz"),
                        help="output of experiments.compare_bases with configs/compare_bases_tuned.toml (default: %(default)s)")
    parser.add_argument("--step-size-study", type=Path, default=Path("results/step_size_study/results.npz"),
                        help="output of experiments.step_size_study (default: %(default)s)")
    parser.add_argument("--maze", type=Path, default=Path("results/maze_td_vs_mc/errors.npz"),
                        help="output of experiments.maze_td_vs_mc (default: %(default)s)")
    parser.add_argument("--maze-step-size", type=Path, default=Path("results/maze_step_size_study/results.npz"),
                        help="output of experiments.maze_step_size_study (default: %(default)s)")
    parser.add_argument("--out-dir", type=Path, default=Path("report/figures"), help="output folder (default: %(default)s)")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for draw, path, script in [(learning_curves, args.compare_bases, "compare_bases"),
                               (learning_curves_tuned, args.compare_bases_tuned, "compare_bases --config configs/compare_bases_tuned.toml"),
                               (step_size, args.step_size_study, "step_size_study"),
                               (maze_learning_curves, args.maze, "maze_td_vs_mc"),
                               (maze_step_size, args.maze_step_size, "maze_step_size_study")]:
        if path.exists():
            draw(path, args.out_dir)
        else:
            print(f"Skipped {path}: not found (run python -m experiments.{script} first)")
    random_walk_true_value(args.out_dir)
    maze_true_value(args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
