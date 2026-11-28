"""Step-size study for one feature map: gradient MC for every (step size, seed) pair, in parallel processes.

    python -m experiments.sweep_gradient_mc                       # settings in configs/sweep.toml
    python -m experiments.sweep_gradient_mc --features fourier --order 10 --alphas 1e-5 5e-5 1e-4

Outputs in --out-dir: errors.npz (sqrt(VE) per step size, seed and episode), manifest.json,
learning_curves.png and step_size.png. A tuning study, so it uses seeds 0..N-1 by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from experiments.config import TUNING_SEED_START, add_run_args, non_negative_int, parse_args, positive_int, seed_list
from experiments.parallel import sweep
from experiments.results import Clock, save_results
from experiments.runs import WalkConfig, feature_params, run_random_walk, walk_truth
from features import FEATURES
from plotting.curves import plot_learning_curves, plot_step_size
from plotting.style import COLORS, format_alpha, format_seeds, save_figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gradient MC over several step sizes and seeds, in parallel processes.")
    parser.add_argument("--features", choices=sorted(FEATURES), default="aggregation", help="feature map (default: %(default)s)")
    parser.add_argument("--groups", type=positive_int, default=10, help="groups for --features aggregation (default: %(default)s)")
    parser.add_argument("--order", type=non_negative_int, default=5, help="order for --features polynomial / fourier (default: %(default)s)")
    parser.add_argument("--alphas", type=float, nargs="+", default=[1e-5, 2e-5, 5e-5, 1e-4], help="step sizes (default: %(default)s)")
    add_run_args(parser, seed_start=TUNING_SEED_START, episodes=5000, out_dir=None,
                 out_dir_help="output folder (default: results/gradient_mc_sweep/<features>)")
    args = parse_args(parser, argv, "sweep.toml")
    if len(args.alphas) > len(COLORS):
        parser.error(f"at most {len(COLORS)} step sizes, so each gets its own colour")

    alphas = sorted(args.alphas)
    seeds = seed_list(args)
    params = feature_params(args.features, args.groups, args.order)
    configs = [WalkConfig(args.features, params, alpha) for alpha in alphas]
    feature_label = configs[0].make_features().label
    out_dir = args.out_dir or Path("results/gradient_mc_sweep") / args.features

    print(f"{len(configs) * len(seeds)} runs ({feature_label}: {len(alphas)} step sizes x {format_seeds(seeds)}, "
          f"{args.episodes:,} episodes each) on {args.workers} processes")
    clock = Clock()
    errors = sweep(configs, seeds, args.episodes, args.workers, run_random_walk, *walk_truth())
    clock.stop()
    save_results(out_dir, "errors.npz", dict(errors=errors, alphas=alphas, seeds=seeds, episodes=args.episodes),
                 args, experiment="sweep_gradient_mc", seeds=seeds, clock=clock)

    print("alpha        final sqrt(VE)   mean sqrt(VE) over episodes")
    for i, alpha in enumerate(alphas):
        print(f"{alpha:<12g} {errors[i, :, -1].mean():.4f}           {errors[i].mean():.4f}")

    subtitle = f"{feature_label} · {args.episodes:,} episodes · mean of {format_seeds(seeds)} · 95% CI"
    labels = [rf"$\alpha$ = {format_alpha(a)}" for a in alphas]
    save_figure(plot_learning_curves(errors, labels, "Gradient MC learning curves", subtitle)[0],
                out_dir / "learning_curves.png")
    save_figure(plot_step_size(errors, alphas, "Gradient MC step-size sensitivity", subtitle)[0], out_dir / "step_size.png")
    print(f"Saved errors.npz, manifest.json, learning_curves.png and step_size.png to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
