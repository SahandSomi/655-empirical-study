import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported

import numpy as np

from env.random_walk import state_distribution, true_values
from experiments import sweep_gradient_mc
from experiments.gradient_mc_random_walk import run_gradient_mc
from features import StateAggregation


def test_parallel_sweep_matches_serial_runs():
    features = StateAggregation(1000, 10)
    alphas, seeds, episodes = [1e-4, 1e-3], [0, 1], 50
    errors = sweep_gradient_mc.sweep(features, alphas, seeds, episodes, workers=2)

    v_true, mu = true_values(), state_distribution()
    for i, alpha in enumerate(alphas):
        for j, seed in enumerate(seeds):
            serial = run_gradient_mc(features, alpha, episodes, seed, v_true, mu)
            np.testing.assert_array_equal(errors[i, j], serial.errors)


def test_script_writes_results_and_plots(tmp_path):
    args = ["--alphas", "1e-4", "1e-3", "--seeds", "2", "--episodes", "50", "--workers", "2",
            "--out-dir", str(tmp_path)]
    assert sweep_gradient_mc.main(args) == 0
    saved = np.load(tmp_path / "errors.npz")
    assert saved["errors"].shape == (2, 2, 50)
    np.testing.assert_array_equal(saved["alphas"], [1e-4, 1e-3])
    for name in ("learning_curves.png", "step_size.png"):
        assert (tmp_path / name).stat().st_size > 0
