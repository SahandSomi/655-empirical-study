"""Plot the true value function of the 1000-state random walk.

    python -m env.plot_random_walk
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from env.random_walk import N_STATES, STEP_RANGE, true_values
from plotting.style import AXIS, INK_SECONDARY, SERIES, SURFACE, add_titles, save_figure, style_axes


def plot_true_values(values: np.ndarray, start_state: int | None = None) -> tuple[plt.Figure, plt.Axes]:
    """Plot the true state values for the random walk.

    Args:
        values (np.ndarray): True state values including terminal states.
        start_state (int | None, optional): The starting state to highlight. Defaults to None.

    Returns:
        tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: The figure and axes objects containing the plot.
    """
    n_states = len(values) - 2
    states = np.arange(1, n_states + 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.5), facecolor=SURFACE)

    ax.axhline(0.0, color=AXIS, linewidth=0.8, zorder=1)
    if start_state is not None:
        ax.axvline(start_state, color=AXIS, linewidth=0.8, linestyle="--", zorder=1)
        ax.annotate(f"start state {start_state}", xy=(start_state, -0.92), xytext=(6, 0),
                    textcoords="offset points", color=INK_SECONDARY, fontsize=9)

    ax.plot(states, values[1:-1], color=SERIES, linewidth=2, zorder=2)

    ax.set_xlim(1, n_states)
    ax.set_ylim(-1, 1)
    if n_states == N_STATES:
        ax.set_xticks([1, 200, 400, 600, 800, 1000])
    ax.set_xlabel("State", color=INK_SECONDARY)
    ax.set_ylabel("Value scale", color=INK_SECONDARY)
    style_axes(ax)
    add_titles(ax, rf"True value $v_\pi$ of the {n_states}-state random walk",
               rf"{n_states}-state random walk · computed by iterative policy evaluation")
    fig.tight_layout()
    return fig, ax


def main(argv: list[str] | None = None) -> int:
    """Plot the true value of the 1000-state random walk.

    Args:
        argv (list[str] | None, optional): Command-line arguments. Defaults to None.

    Returns:
        int: Exit code (0 for success).
    """
    parser = argparse.ArgumentParser(description="Plot the true value of the 1000-state random walk.")
    parser.add_argument("--out", type=Path, default=Path("results/figures/random_walk_true_value.png"),
                        help="where to save the figure (default: %(default)s)")
    parser.add_argument("--show", action="store_true", help="open the figure in a window")
    args = parser.parse_args(argv)

    values = true_values(N_STATES, STEP_RANGE)
    start = N_STATES // 2
    for s in (1, 100, start, start + 1, 900, N_STATES):
        print(f"v({s:>4}) = {values[s]:+.6f}")

    fig, _ = plot_true_values(values, start_state=start)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, args.out, show=args.show)
    print(f"Saved figure to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
