"""Heat maps of the Dyna Maze's true value v_pi and on-policy distribution mu.

    python -m env.plot_maze
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from env.maze import CELLS, COLS, GAMMA, GOAL, ROWS, START, WALLS, state_distribution, state_of, true_values
from plotting.style import INK, INK_SECONDARY, SURFACE, save_figure

# One sequential hue (light to dark blue) for magnitude; walls are a neutral ink.
BLUES = LinearSegmentedColormap.from_list("blues", ["#eaf2fc", "#257de0", "#0b3a73"])
WALL = "#4d4d4d"


def _grid(values: np.ndarray) -> np.ndarray:
    """Convert a per-state array into a ROWS x COLS grid, with walls and goal as NaN.

    Args:
        values (np.ndarray): Per-state array indexed by state number.

    Returns:
        np.ndarray: ROWS x COLS grid with walls and goal as NaN.
    """
    grid = np.full((ROWS, COLS), np.nan)
    for s, (r, c) in enumerate(CELLS, start=1):
        grid[r, c] = values[s]
    return grid


def plot_heatmap(ax, values: np.ndarray, title: str, fmt) -> None:
    """Heat map of one per-state quantity on the maze, log colour scale, value printed in each cell.

    Args:
        ax: The matplotlib axis to plot on.
        values (np.ndarray): Per-state array indexed by state number.
        title (str): Title of the heat map.
        fmt: Function to format the values for display.

    Returns:
        None
    """
    grid = _grid(values)
    norm = LogNorm(vmin=np.nanmin(grid), vmax=np.nanmax(grid))
    ax.imshow(grid, cmap=BLUES, norm=norm)

    for r, c in WALLS:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color=WALL))
    for r in range(ROWS):
        for c in range(COLS):
            if (r, c) == GOAL:
                ax.text(c, r, "G", ha="center", va="center", color=INK, fontsize=12, fontweight="bold")
            elif not np.isnan(grid[r, c]):
                dark = norm(grid[r, c]) > 0.45  # light text on the darker half of the scale
                label = fmt(grid[r, c]) + ("\nS" if (r, c) == START else "")
                ax.text(c, r, label, ha="center", va="center", fontsize=7,
                        color=SURFACE if dark else INK, fontweight="bold" if (r, c) == START else None)

    ax.set_xticks(range(COLS))
    ax.set_yticks(range(ROWS))
    ax.tick_params(colors=INK_SECONDARY, labelcolor=INK_SECONDARY, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, loc="left", color=INK, fontsize=10)


def plot_maze(values: np.ndarray, mu: np.ndarray) -> tuple[plt.Figure, np.ndarray]:
    """True value v_pi and on-policy distribution mu of the maze, side by side.

    Args:
        values (np.ndarray): Per-state array of true values indexed by state number.
        mu (np.ndarray): Per-state array of on-policy distribution indexed by state number.

    Returns:
        tuple: Matplotlib figure and axes containing the plots.
    """

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    plot_heatmap(axes[0], values, r"True value $v_\pi(s)$", lambda v: f"{v:.3f}" if v >= 0.001 else f"{v:.0e}")
    plot_heatmap(axes[1], mu, r"On-policy distribution $\mu(s)$", lambda m: f"{100 * m:.2g}%")
    fig.text(0.01, 0.97, "Maze (Example 8.1) under the equiprobable random policy",
             color=INK, fontsize=12, va="top")
    fig.text(0.01, 0.91, f"+1 on reaching G, γ = {GAMMA} · walls dark grey · log colour scale",
             color=INK_SECONDARY, fontsize=9, va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    return fig, axes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot the true value and state distribution of the Maze.")
    parser.add_argument("--out", type=Path, default=Path("results/figures/maze_true_value.png"),
                        help="where to save the figure (default: %(default)s)")
    parser.add_argument("--show", action="store_true", help="open the figure in a window")
    args = parser.parse_args(argv)

    values, mu = true_values(), state_distribution()
    start = state_of(START)
    print(f"v(S) = {values[start]:.6f}, max v = {values.max():.6f}, mu(S) = {mu[start]:.4f}")

    fig, _ = plot_maze(values, mu)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, args.out, show=args.show)
    print(f"Saved figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
