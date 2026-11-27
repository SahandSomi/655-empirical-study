
"""Run gradient MC for many (configuration, seed) pairs in parallel processes, then plot the results.

A configuration is a feature map plus a step size. A pool of (CPU count - 2) worker processes takes
(configuration, seed) tasks from the pool's queue; each task is one call of ``run_gradient_mc``.
Processes, not threads: the runs are pure-Python CPU work, which threads can't run in parallel.

Step-size study for one feature map:

    python -m experiments.sweep_gradient_mc
    python -m experiments.sweep_gradient_mc --features fourier --order 10 --alphas 1e-5 5e-5 1e-4

Outputs in --out-dir: errors.npz (sqrt(VE) per configuration, seed and episode),
learning_curves.png and step_size.png. ``experiments.compare_bases`` uses the same ``sweep`` to
compare feature maps (Figure 9.5).
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from env.plot_random_walk import AXIS, GRID, INK, INK_SECONDARY, SERIES, SURFACE
from env.random_walk import N_STATES, state_distribution, true_values
from experiments.config import parse_args
from experiments.gradient_mc_random_walk import feature_params, format_alpha, run_gradient_mc
from features import FEATURES, FeatureMap, make_features

# Categorical colours in fixed order: one per line.
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]


@dataclass
class Config:
    """One learning setup: a feature map (by name and constructor arguments) and a step size."""

    features: str  # a key of features.FEATURES
    params: dict = field(default_factory=dict)  # e.g. {"n_groups": 10} or {"order": 5}
    alpha: float = 1e-4

    def make_features(self) -> FeatureMap:
        return make_features(self.features, N_STATES, **self.params)


# --- worker side ----------------------------------------------------------------

_shared: dict = {}  # filled once in every worker process by init_worker
_feature_cache: dict = {}  # feature maps this worker has built, by (name, params)


def init_worker(v_true: np.ndarray, mu: np.ndarray, episodes: int) -> None:
    """Give a worker the inputs that every task shares, so they aren't sent with each task."""
    _shared.update(v_true=v_true, mu=mu, episodes=episodes)


def run_one(task: tuple[int, int, Config, int]) -> tuple[int, int, np.ndarray]:
    """One run. ``task`` is (config index, seed index, config, seed); returns the indices and sqrt(VE) per episode."""
    i, j, config, seed = task
    key = (config.features, tuple(sorted(config.params.items())))
    if key not in _feature_cache:
        _feature_cache[key] = config.make_features()
    result = run_gradient_mc(_feature_cache[key], config.alpha, _shared["episodes"], seed, _shared["v_true"], _shared["mu"])
    return i, j, result.errors


# --- parent side ----------------------------------------------------------------


def sweep(configs: list[Config], seeds: list[int], episodes: int, workers: int) -> np.ndarray:
    """Run every (config, seed) pair on a pool of ``workers`` processes.

    Returns:
        np.ndarray: errors[i, j, e] = sqrt(VE) after episode e of the run with configs[i] and seeds[j].
    """
    v_true, mu = true_values(), state_distribution()
    tasks = [(i, j, config, seed) for i, config in enumerate(configs) for j, seed in enumerate(seeds)]
    errors = np.empty((len(configs), len(seeds), episodes))

    with mp.Pool(workers, initializer=init_worker, initargs=(v_true, mu, episodes)) as pool:
        for done, (i, j, run_errors) in enumerate(pool.imap_unordered(run_one, tasks), start=1):
            errors[i, j] = run_errors
            c = configs[i]
            print(f"  {done:>4}/{len(tasks)}  {c.features} {c.params}  alpha={c.alpha:g}  seed={seeds[j]}", flush=True)
    return errors


def mean_and_ci(x: np.ndarray, axis: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Mean over ``axis`` and the half-width of its 95% confidence interval (1.96 standard errors)."""
    n = x.shape[axis]
    half = 1.96 * x.std(axis=axis, ddof=1) / np.sqrt(n) if n > 1 else np.zeros_like(x.mean(axis=axis))
    return x.mean(axis=axis), half


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_SECONDARY, labelcolor=INK_SECONDARY)


def _titles(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=24)
    ax.text(0.0, 1.03, subtitle, transform=ax.transAxes, color=INK_SECONDARY, fontsize=9)


def plot_learning_curves(errors: np.ndarray, labels: list[str], title: str, subtitle: str,
                         colors: list[str] | None = None, linestyles: list[str] | None = None):
    """Mean sqrt(VE) per episode for each configuration, with a 95% CI band over seeds."""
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
    ax.set_ylabel(r"RMS value error $\sqrt{\overline{VE}}$", color=INK_SECONDARY)
    legend = ax.legend(frameon=False, loc="upper right")
    for text in legend.get_texts():
        text.set_color(INK)
    _style(ax)
    _titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def plot_step_size(errors: np.ndarray, alphas: list[float], title: str, subtitle: str):
    """Mean sqrt(VE) over all episodes of a run, against alpha, with 95% CI error bars over seeds."""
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
    _style(ax)
    _titles(ax, title, subtitle)
    fig.tight_layout()
    return fig, ax


def default_workers() -> int:
    return max(1, (os.cpu_count() or 1) - 2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gradient MC over several step sizes and seeds, in parallel processes.")
    parser.add_argument("--features", choices=sorted(FEATURES), default="aggregation", help="feature map (default: %(default)s)")
    parser.add_argument("--groups", type=int, default=10, help="groups for --features aggregation (default: %(default)s)")
    parser.add_argument("--order", type=int, default=5, help="order for --features polynomial / fourier (default: %(default)s)")
    parser.add_argument("--alphas", type=float, nargs="+", default=[1e-5, 2e-5, 5e-5, 1e-4], help="step sizes (default: %(default)s)")
    parser.add_argument("--seeds", type=int, default=30, help="runs per step size, seeds 0..N-1 (default: %(default)s)")
    parser.add_argument("--episodes", type=int, default=5000, help="episodes per run (default: %(default)s)")
    parser.add_argument("--workers", type=int, default=default_workers(), help="worker processes (default: CPU count - 2 = %(default)s)")
    parser.add_argument("--out-dir", type=Path, default=None, help="output folder (default: results/gradient_mc_sweep/<features>)")
    args = parse_args(parser, argv, "sweep.toml")
    if len(args.alphas) > len(COLORS):
        parser.error(f"at most {len(COLORS)} step sizes, so each gets its own colour")

    alphas = sorted(args.alphas)
    seeds = list(range(args.seeds))
    params = feature_params(args.features, args.groups, args.order)
    configs = [Config(args.features, params, alpha) for alpha in alphas]
    feature_label = configs[0].make_features().label
    out_dir = args.out_dir or Path("results/gradient_mc_sweep") / args.features

    print(f"{len(configs) * len(seeds)} runs ({feature_label}: {len(alphas)} step sizes x {len(seeds)} seeds, "
          f"{args.episodes:,} episodes each) on {args.workers} processes")
    start = time.perf_counter()
    errors = sweep(configs, seeds, args.episodes, args.workers)
    print(f"Finished in {time.perf_counter() - start:.1f} s")

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "errors.npz", errors=errors, alphas=alphas, seeds=seeds, episodes=args.episodes)

    print("alpha        final sqrt(VE)   mean sqrt(VE) over episodes")
    for i, alpha in enumerate(alphas):
        print(f"{alpha:<12g} {errors[i, :, -1].mean():.4f}           {errors[i].mean():.4f}")

    subtitle = f"{feature_label} · {args.episodes:,} episodes · mean of {len(seeds)} seeds · 95% CI"
    labels = [rf"$\alpha$ = {format_alpha(a)}" for a in alphas]
    figures = {
        "learning_curves.png": plot_learning_curves(errors, labels, "Gradient MC learning curves", subtitle)[0],
        "step_size.png": plot_step_size(errors, alphas, "Gradient MC step-size sensitivity", subtitle)[0],
    }
    for name, fig in figures.items():
        fig.savefig(out_dir / name, dpi=150, facecolor=SURFACE)
        plt.close(fig)
    print(f"Saved errors.npz, learning_curves.png and step_size.png to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
