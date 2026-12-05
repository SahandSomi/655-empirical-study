"""Shared chart style: one palette, axis styling and text formatting for every figure in the project."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt

# Light surface, ink for text, one accent for single-series charts.
SURFACE = "#ffffff"
SERIES = "#257de0"
INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"

# Categorical colours in a fixed order: line k always gets COLORS[k].
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]


def style_axes(ax) -> None:
    """Light background, horizontal grid, no top/right spines, secondary-ink ticks."""
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelcolor=INK_SECONDARY)


def add_titles(ax, title: str, subtitle: str) -> None:
    """Left-aligned title with a smaller subtitle line between it and the plot."""
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=24)
    ax.text(0.0, 1.03, subtitle, transform=ax.transAxes, color=INK_SECONDARY, fontsize=9)


def style_legend(legend) -> None:
    for text in legend.get_texts():
        text.set_color(INK)


def save_figure(fig, path: Path, show: bool = False, close: bool = True, **kwargs) -> None:
    """Save ``fig`` on the chart surface colour (150 dpi unless overridden), optionally show it, then close it
    (``close=False`` keeps it open, to save it again in another format)."""
    kwargs.setdefault("dpi", 150)
    fig.savefig(path, facecolor=SURFACE, **kwargs)
    if show:
        plt.show()
    if close:
        plt.close(fig)


def format_alpha(alpha: float) -> str:
    """Step size for plot text: 0.01 stays 0.01; below 1e-3, 2e-05 becomes 2×10⁻⁵ (matplotlib mathtext)."""
    if alpha >= 1e-3:
        return f"{alpha:g}"
    mantissa, exponent = f"{alpha:e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    prefix = "" if mantissa == "1" else rf"{mantissa}\times"
    return rf"${prefix}10^{{{int(exponent)}}}$"


def format_seeds(seeds: Sequence[int]) -> str:
    """'30 seeds (1000–1029)' for a contiguous range, otherwise '30 seeds'."""
    seeds = [int(s) for s in seeds]
    n = len(seeds)
    if n > 1 and seeds == list(range(seeds[0], seeds[0] + n)):
        return f"{n} seeds ({seeds[0]}–{seeds[-1]})"
    return f"{n} seed{'s' if n != 1 else ''}"
