"""Gradient Monte Carlo on the 1000-state random walk: one seeded run, plus a Figure 9.1-style plot.

``run_gradient_mc`` is the unit of every experiment. It depends only on its arguments, gives the
same result for the same seed, and records sqrt(VE) after every episode. Averaging over seeds and
step-size studies are loops over it:

    results = [run_gradient_mc(features, alpha, episodes, seed, v_true, mu) for seed in range(30)]
    mean_curve = np.mean([r.errors for r in results], axis=0)

Command line (defaults are the book's Figure 9.1 settings, about a minute):

    python -m experiments.gradient_mc_random_walk
    python -m experiments.gradient_mc_random_walk --episodes 5000 --alpha 1e-4 --seed 3 --show
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from agents import GradientMC, run_episode
from env.random_walk import N_STATES, STEP_RANGE, RandomWalk, state_distribution, true_values
from experiments.config import parse_args
from experiments.metrics import rms_value_error
from features import FEATURES, FeatureMap, make_features

import matplotlib.pyplot as plt

from env.plot_random_walk import AXIS, GRID, INK, INK_SECONDARY, SERIES, SURFACE

@dataclass
class RunResult:
    """Outcome of one run of gradient MC."""

    alpha: float
    seed: int
    errors: np.ndarray  # shape (episodes,): sqrt(VE) after each episode
    lengths: np.ndarray  # shape (episodes,): steps in each episode
    w: np.ndarray  # final weights


def run_gradient_mc(
    features: FeatureMap,
    alpha: float,
    episodes: int,
    seed: int,
    v_true: np.ndarray,
    mu: np.ndarray,
    n_states: int = N_STATES,
    step_range: int = STEP_RANGE,
    progress: Callable[[int, float], None] | None = None,
) -> RunResult:
    """Train a fresh gradient MC agent for ``episodes`` episodes on a freshly seeded random walk.

    Args:
        features (FeatureMap): Feature map; it is only read, so one instance can serve many runs.
        alpha (float): Step size.
        episodes (int): Number of episodes.
        seed (int): Seed for the environment. The agent itself has no randomness.
        v_true (np.ndarray): True values indexed by state number, from ``true_values``.
        mu (np.ndarray): State distribution indexed by state number, from ``state_distribution``.
        n_states (int, optional): Number of non-terminal states. Defaults to N_STATES.
        step_range (int, optional): Maximum jump in either direction. Defaults to STEP_RANGE.
        progress (Callable[[int, float], None] | None, optional): Called as progress(episode, error)
            after every tenth of the run. Defaults to None.

    Returns:
        RunResult: Per-episode sqrt(VE) and episode lengths, and the final weights.
    """
    if features.n_states != n_states:
        raise ValueError(f"features cover {features.n_states} states, the walk has {n_states}")

    env = RandomWalk(n_states=n_states, step_range=step_range, seed=seed)
    agent = GradientMC(features, alpha)

    X = features.matrix() 
    v_true_s, mu_s = v_true[1:-1], mu[1:-1]
    report_every = max(1, episodes // 10)

    errors = np.empty(episodes)
    lengths = np.empty(episodes, dtype=int)
    for episode in range(episodes):
        lengths[episode] = run_episode(env, agent)
        errors[episode] = rms_value_error(X @ agent.w, v_true_s, mu_s)
        if progress is not None and (episode + 1) % report_every == 0:
            progress(episode + 1, errors[episode])

    return RunResult(alpha=alpha, seed=seed, errors=errors, lengths=lengths, w=agent.w.copy())


def feature_params(name: str, groups: int = 10, order: int = 5) -> dict:
    """Constructor arguments for the feature map ``name`` from command-line options."""
    return {"n_groups": groups} if name == "aggregation" else {"order": order}


def format_alpha(alpha: float) -> str:
    """Step size for plot text: 0.01 stays 0.01; below 1e-3, 2e-05 becomes 2×10⁻⁵ (matplotlib mathtext)."""
    if alpha >= 1e-3:
        return f"{alpha:g}"
    mantissa, exponent = f"{alpha:e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    prefix = "" if mantissa == "1" else rf"{mantissa}\times"
    return rf"${prefix}10^{{{int(exponent)}}}$"


def plot_value_estimate(v_true: np.ndarray, v_hat: np.ndarray, mu: np.ndarray, subtitle: str, error: float | None = None):
    """Figure 9.1-style plot: v_pi and v_hat on top, the state distribution mu below.

    All arrays are indexed by state number including terminals. ``error`` (sqrt(VE)) is printed
    in the value panel when given. Returns ``(fig, (ax_v, ax_mu))``.
    """

    estimate_color = "#f47230" 
    mu_fill, mu_edge = "#d4d4d4", "#9c9c9c"

    n_states = len(v_true) - 2
    states = np.arange(1, n_states + 1)
    fig, (ax_v, ax_mu) = plt.subplots(
        2, 1, sharex=True, figsize=(7.5, 6.0), gridspec_kw={"height_ratios": [3, 1]}, facecolor=SURFACE
    )

    ax_v.axhline(0.0, color=AXIS, linewidth=0.8, zorder=1)
    ax_v.plot(states, v_true[1:-1], color=SERIES, linewidth=1.5, label=r"True value $v_\pi$", zorder=2)
    ax_v.plot(states, v_hat[1:-1], color=estimate_color, linewidth=2, label=r"Gradient MC estimate $\hat v$", zorder=3)
    ax_v.set_ylim(-1, 1)
    ax_v.set_ylabel("Value scale", color=INK_SECONDARY)
    legend = ax_v.legend(loc="upper left", frameon=False)
    for text in legend.get_texts():
        text.set_color(INK)
    if error is not None:
        ax_v.text(0.98, 0.04, rf"$\sqrt{{\overline{{VE}}}}$ = {error:.4f}", transform=ax_v.transAxes,
                  ha="right", va="bottom", color=INK, fontsize=10)

    ax_mu.fill_between(states, mu[1:-1], color=mu_fill, linewidth=0, zorder=2)
    ax_mu.plot(states, mu[1:-1], color=mu_edge, linewidth=1, zorder=3)
    ax_mu.set_ylim(0, mu.max() * 1.15)
    ax_mu.set_ylabel(r"Distribution $\mu$", color=INK_SECONDARY)
    ax_mu.set_xlabel("State", color=INK_SECONDARY)
    ax_mu.set_xlim(1, n_states)
    if n_states == N_STATES:
        ax_mu.set_xticks([1, 200, 400, 600, 800, 1000])

    for ax in (ax_v, ax_mu):
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=INK_SECONDARY, labelcolor=INK_SECONDARY)

    ax_v.set_title("Gradient Monte Carlo on the random walk", loc="left", color=INK, fontsize=12, pad=24)
    ax_v.text(0.0, 1.03, subtitle, transform=ax_v.transAxes, color=INK_SECONDARY, fontsize=9)
    fig.tight_layout()
    return fig, (ax_v, ax_mu)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run gradient Monte Carlo once on the 1000-state random walk and plot v_hat.")
    parser.add_argument("--features", choices=sorted(FEATURES), default="aggregation", help="feature map (default: %(default)s)")
    parser.add_argument("--groups", type=int, default=10, help="number of groups for --features aggregation (default: %(default)s)")
    parser.add_argument("--order", type=int, default=5, help="order for --features polynomial / fourier (default: %(default)s)")
    parser.add_argument("--alpha", type=float, default=2e-5, help="step size (default: %(default)s)")
    parser.add_argument("--episodes", type=int, default=100_000, help="number of episodes (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=0, help="environment seed (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=None, help="figure path (default: results/figures/gradient_mc_<features>.png)")
    parser.add_argument("--show", action="store_true", help="open the figure in a window")
    args = parse_args(parser, argv, "gradient_mc.toml")

    features = make_features(args.features, N_STATES, **feature_params(args.features, args.groups, args.order))
    feature_label = features.label
    out = args.out or Path(f"results/figures/gradient_mc_{args.features}.png")

    v_true = true_values(N_STATES, STEP_RANGE)
    mu = state_distribution(N_STATES, STEP_RANGE)

    print(f"Gradient MC, {feature_label}, alpha={args.alpha:g}, {args.episodes:,} episodes, seed {args.seed}")
    start = time.perf_counter()
    result = run_gradient_mc(
        features, args.alpha, args.episodes, args.seed, v_true, mu,
        progress=lambda ep, err: print(f"  episode {ep:>9,}  RMS value error {err:.4f}"),
    )
    elapsed = time.perf_counter() - start
    print(f"Final RMS value error {result.errors[-1]:.4f} after {elapsed:.1f} s "
          f"(mean episode length {result.lengths.mean():.1f} steps)")

    import matplotlib.pyplot as plt

    v_hat = np.zeros(N_STATES + 2)
    v_hat[1:-1] = features.matrix() @ result.w
    subtitle = (f"{N_STATES} states · {feature_label} · α = {format_alpha(args.alpha)} · "
                f"{args.episodes:,} episodes · seed {args.seed}")
    fig, _ = plot_value_estimate(v_true, v_hat, mu, subtitle, error=result.errors[-1])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    print(f"Saved figure to {out}")

    if args.show:
        plt.show()
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
