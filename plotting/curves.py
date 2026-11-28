"""Chart types shared by several experiments: learning curves and step-size sensitivity."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from plotting.style import COLORS, INK_SECONDARY, SERIES, SURFACE, add_titles, format_alpha, style_axes, style_legend

RVE_LABEL = r"RMS value error $\sqrt{\overline{VE}}$"


def mean_and_ci(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean over ``axis`` and the half-width of its 95% confidence interval (1.96 standard errors)."""
    n = x.shape[axis]
    half = 1.96 * x.std(axis=axis, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(x.mean(axis=axis))
    return x.mean(axis=axis), half


def plot_learning_curves(errors: np.ndarray, labels: list[str], title: str, subtitle: str,
                         colors: list[str] | None = None, linestyles: list[str] | None = None):
    """Mean sqrt(VE) per episode for each configuration, with a 95% CI band over seeds.

    ``errors[config, seed, episode]``. Returns ``(fig, ax)``.
    """
    colors = colors or COLORS[: len(labels)]
    linestyles = linestyles or ["-"] * len(labels)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=SURFACE)
    episodes = np.arange(1, errors.shape[2] + 1)
    for i, label in enumerate(labels):
        mean, half = mean_and_ci(errors[i])
        ax.fill_between(episodes, mean - half, mean + half, color=colors[i], alpha=0.2, linewidth=0)
        ax.plot(episodes, mean, color=colors[i], linestyle=linestyles[i], linewidth=2, label=label)
    ax.set_xlim(1, episodes[-1])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Episode", color=INK_SECONDARY)
    ax.set_ylabel(RVE_LABEL, color=INK_SECONDARY)
    style_legend(ax.legend(frameon=False, loc="upper right"))
    style_axes(ax)
    add_titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def plot_step_size(errors: np.ndarray, alphas: list[float], title: str, subtitle: str):
    """Mean sqrt(VE) over all episodes of a run, against alpha, with 95% CI error bars over seeds.

    ``errors[alpha, seed, episode]``. Returns ``(fig, ax)``.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=SURFACE)
    mean, half = mean_and_ci(errors.mean(axis=2), axis=1)  # one number per run, then over seeds
    ax.errorbar(alphas, mean, yerr=half, color=SERIES, linewidth=2, marker="o", markersize=8,
                capsize=4, markeredgecolor=SURFACE, markeredgewidth=2)
    ax.set_xscale("log")
    ax.set_xticks(alphas)
    ax.set_xticklabels([format_alpha(a) for a in alphas])
    ax.minorticks_off()
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r"Step size $\alpha$", color=INK_SECONDARY)
    ax.set_ylabel(r"Mean $\sqrt{\overline{VE}}$ over all episodes", color=INK_SECONDARY)
    style_axes(ax)
    add_titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def plot_sensitivity(values: np.ndarray, alphas: np.ndarray, labels: list[str], ylabel: str,
                     subtitle: str, initial_error: float, title: str = "Gradient MC step-size sensitivity",
                     xlabel: str = r"Step size $\alpha$ (log scale)", legend_loc: str = "upper right"):
    """One line per label: mean over seeds against alpha (log x), 95% CI band, best alpha marked.

    ``values[line, alpha, seed]``. The y-axis stops a little above the error of w = 0, so a step size
    that makes learning diverge leaves the top of the plot instead of squashing the rest.
    ``legend_loc="below"`` puts the legend in a strip under the plot. Returns ``(fig, ax)``.
    """
    fig, ax = plt.subplots(figsize=(7.5, 4.8), facecolor=SURFACE)
    for k, label in enumerate(labels):
        mean, half = mean_and_ci(values[k], axis=1)
        ax.fill_between(alphas, mean - half, mean + half, color=COLORS[k], alpha=0.2, linewidth=0)
        ax.plot(alphas, mean, color=COLORS[k], linewidth=2, label=label)
        best = np.nanargmin(mean)
        ax.plot(alphas[best], mean[best], marker="o", markersize=8, color=COLORS[k],
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
    ax.set_xscale("log")
    ax.set_xlim(alphas[0], alphas[-1])
    decades = 10.0 ** np.arange(np.ceil(np.log10(alphas[0])), np.floor(np.log10(alphas[-1])) + 1)
    ax.set_xticks(decades)
    ax.set_xticklabels([format_alpha(a) for a in decades])
    ax.set_ylim(0, 1.1 * initial_error)
    ax.set_xlabel(xlabel, color=INK_SECONDARY)
    ax.set_ylabel(ylabel, color=INK_SECONDARY)
    note = "Dots mark each line's best step size."
    if legend_loc == "below":
        legend = fig.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 0.04), ncol=2)
        fig.text(0.02, 0.01, note, color=INK_SECONDARY, fontsize=8)
    else:
        legend = ax.legend(frameon=False, loc=legend_loc)
        ax.text(0.0, -0.17, note, transform=ax.transAxes, color=INK_SECONDARY, fontsize=8)
    style_legend(legend)
    style_axes(ax)
    add_titles(ax, title, subtitle)
    fig.tight_layout(rect=(0, 0.14, 1, 1) if legend_loc == "below" else (0, 0, 1, 1))
    return fig, ax
