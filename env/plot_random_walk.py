
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from env.random_walk import N_STATES, STEP_RANGE, true_values

# Chart colours (light surface).
SURFACE = "#ffffff"
SERIES = "#257de0"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def plot_true_values(values: np.ndarray, start_state: int | None = None, ax=None) -> tuple[plt.Figure, plt.Axes]:
    """Plot the true state values for the random walk.

    Args:
        values (np.ndarray): True state values including terminal states.
        start_state (int | None, optional): The starting state to highlight. Defaults to None.
        ax (matplotlib.axes.Axes, optional): The axes to plot on. Defaults to None.

    Returns:
        tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The figure and axes objects containing the plot.
    """
    n_states = len(values) - 2
    states = np.arange(1, n_states + 1)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7.5, 4.5), facecolor=SURFACE)
    else:
        fig = ax.figure

    ax.set_facecolor(SURFACE)

    ax.axhline(0.0, color=AXIS, linewidth=0.8, zorder=1)
    if start_state is not None:
        ax.axvline(start_state, color=AXIS, linewidth=0.8, linestyle="--", zorder=1)
        ax.annotate(
            f"start state {start_state}",
            xy=(start_state, -0.92),
            xytext=(6, 0),
            textcoords="offset points",
            color=INK_SECONDARY,
            fontsize=9,
        )

    ax.plot(states, values[1:-1], color=SERIES, linewidth=2, zorder=2)

    ax.set_xlim(1, n_states)
    ax.set_ylim(-1, 1)
    if n_states == N_STATES:
        ax.set_xticks([1, 200, 400, 600, 800, 1000])
    ax.set_xlabel("State", color=INK_SECONDARY)
    ax.set_ylabel("Value scale", color=INK_SECONDARY)

    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelcolor=INK_SECONDARY)

    ax.set_title(
        rf"True value $v_\pi$ of the {n_states}-state random walk",
        loc="left",
        color=INK,
        fontsize=12,
        pad=24,
    )
    ax.text(
        0.0,
        1.03,
        rf"{n_states}-state random walk · computed by iterative policy evaluation",
        transform=ax.transAxes,
        color=INK_SECONDARY,
        fontsize=9,
    )
    fig.tight_layout()
    return fig, ax


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plot the true value of the 1000-state random walk.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results/figures/random_walk_true_value.png"),
        help="where to save the figure (default: %(default)s)",
    )
    parser.add_argument("--show", action="store_true", help="open the figure in a window")
    args = parser.parse_args(argv)

    values = true_values(N_STATES, STEP_RANGE)
    start = N_STATES // 2
    for s in (1, 100, start, start + 1, 900, N_STATES):
        print(f"v({s:>4}) = {values[s]:+.6f}")

    fig, _ = plot_true_values(values, start_state=start)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"Saved figure to {args.out}")

    if args.show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
