"""Gradient Monte Carlo on the 1000-state random walk: one seeded run, plus a Figure 9.1-style plot.

The run itself is ``experiments.runs.run_gradient_mc``; this script picks the settings and draws
v_hat against v_pi with the state distribution underneath.

Command line (defaults are the book's Figure 9.1 settings, about a minute):

    python -m experiments.gradient_mc_random_walk
    python -m experiments.gradient_mc_random_walk --episodes 5000 --alpha 1e-4 --seed 3 --show
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from env.random_walk import N_STATES
from experiments.config import non_negative_int, parse_args, positive_int
from experiments.results import Clock
from experiments.runs import feature_params, run_gradient_mc, walk_truth
from features import FEATURES, make_features
from plotting.style import AXIS, COLORS, INK, INK_SECONDARY, SERIES, SURFACE, format_alpha, save_figure, style_axes, style_legend

RANDOM_WALK_TICKS = [1, 200, 400, 600, 800, 1000]


def plot_value_estimate(v_true: np.ndarray, v_hat: np.ndarray, mu: np.ndarray, subtitle: str, error: float | None = None):
    """Figure 9.1-style plot: v_pi and v_hat on top, the state distribution mu below.

    All arrays are indexed by state number including terminals. ``error`` (sqrt(VE)) is printed
    in the value panel when given. Returns ``(fig, (ax_v, ax_mu))``.
    """
    mu_fill, mu_edge = "#d4d4d4", "#9c9c9c"

    n_states = len(v_true) - 2
    states = np.arange(1, n_states + 1)
    fig, (ax_v, ax_mu) = plt.subplots(
        2, 1, sharex=True, figsize=(7.5, 6.0), gridspec_kw={"height_ratios": [3, 1]}, facecolor=SURFACE
    )

    ax_v.axhline(0.0, color=AXIS, linewidth=0.8, zorder=1)
    ax_v.plot(states, v_true[1:-1], color=SERIES, linewidth=1.5, label=r"True value $v_\pi$", zorder=2)
    ax_v.plot(states, v_hat[1:-1], color=COLORS[1], linewidth=2, label=r"Gradient MC estimate $\hat v$", zorder=3)
    ax_v.set_ylim(-1, 1)
    ax_v.set_ylabel("Value scale", color=INK_SECONDARY)
    style_legend(ax_v.legend(loc="upper left", frameon=False))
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
        ax_mu.set_xticks(RANDOM_WALK_TICKS)

    for ax in (ax_v, ax_mu):
        style_axes(ax)

    ax_v.set_title("Gradient Monte Carlo on the random walk", loc="left", color=INK, fontsize=12, pad=24)
    ax_v.text(0.0, 1.03, subtitle, transform=ax_v.transAxes, color=INK_SECONDARY, fontsize=9)
    fig.tight_layout()
    return fig, (ax_v, ax_mu)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run gradient Monte Carlo once on the 1000-state random walk and plot v_hat.")
    parser.add_argument("--features", choices=sorted(FEATURES), default="aggregation", help="feature map (default: %(default)s)")
    parser.add_argument("--groups", type=positive_int, default=10, help="number of groups for --features aggregation (default: %(default)s)")
    parser.add_argument("--order", type=non_negative_int, default=5, help="order for --features polynomial / fourier (default: %(default)s)")
    parser.add_argument("--alpha", type=float, default=2e-5, help="step size (default: %(default)s)")
    parser.add_argument("--episodes", type=positive_int, default=100_000, help="number of episodes (default: %(default)s)")
    parser.add_argument("--seed", type=non_negative_int, default=0, help="environment seed (default: %(default)s)")
    parser.add_argument("--out", type=Path, default=None, help="figure path (default: results/figures/gradient_mc_<features>.png)")
    parser.add_argument("--show", action="store_true", help="open the figure in a window")
    args = parse_args(parser, argv, "gradient_mc.toml")

    features = make_features(args.features, N_STATES, **feature_params(args.features, args.groups, args.order))
    out = args.out or Path(f"results/figures/gradient_mc_{args.features}.png")
    v_true, mu = walk_truth()

    print(f"Gradient MC, {features.label}, alpha={args.alpha:g}, {args.episodes:,} episodes, seed {args.seed}")
    clock = Clock()
    result = run_gradient_mc(
        features, args.alpha, args.episodes, args.seed, v_true, mu,
        progress=lambda ep, err: print(f"  episode {ep:>9,}  RMS value error {err:.4f}"),
    )
    clock.stop()
    print(f"Final RMS value error {result.errors[-1]:.4f} (mean episode length {result.lengths.mean():.1f} steps)")

    v_hat = np.zeros(N_STATES + 2)
    v_hat[1:-1] = features.matrix() @ result.w
    subtitle = (f"{N_STATES} states · {features.label} · α = {format_alpha(args.alpha)} · "
                f"{args.episodes:,} episodes · seed {args.seed}")
    fig, _ = plot_value_estimate(v_true, v_hat, mu, subtitle, error=result.errors[-1])
    out.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out, show=args.show)
    print(f"Saved figure to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
