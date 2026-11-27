import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported

import numpy as np

from env.random_walk import state_distribution, true_values
from experiments import compare_bases, sweep_gradient_mc
from experiments.gradient_mc_random_walk import run_gradient_mc
from experiments.sweep_gradient_mc import Config


def test_parallel_sweep_matches_serial_runs():
    configs = [
        Config("aggregation", {"n_groups": 10}, 1e-4),
        Config("fourier", {"order": 3}, 1e-4),
        Config("polynomial", {"order": 3}, 1e-3),
    ]
    seeds, episodes = [0, 1], 50
    errors = sweep_gradient_mc.sweep(configs, seeds, episodes, workers=2)
    assert errors.shape == (3, 2, 50)

    v_true, mu = true_values(), state_distribution()
    for i, config in enumerate(configs):
        for j, seed in enumerate(seeds):
            serial = run_gradient_mc(config.make_features(), config.alpha, episodes, seed, v_true, mu)
            np.testing.assert_array_equal(errors[i, j], serial.errors)


def test_sweep_script_writes_results_and_plots(tmp_path):
    args = ["--features", "fourier", "--order", "3", "--alphas", "1e-4", "1e-3", "--seeds", "2",
            "--episodes", "50", "--workers", "2", "--out-dir", str(tmp_path)]
    assert sweep_gradient_mc.main(args) == 0
    saved = np.load(tmp_path / "errors.npz")
    assert saved["errors"].shape == (2, 2, 50)
    np.testing.assert_array_equal(saved["alphas"], [1e-4, 1e-3])
    for name in ("learning_curves.png", "step_size.png"):
        assert (tmp_path / name).stat().st_size > 0


def test_compare_bases_script_writes_results_and_plot(tmp_path):
    args = ["--orders", "2", "3", "--seeds", "2", "--episodes", "30", "--workers", "2", "--out-dir", str(tmp_path)]
    assert compare_bases.main(args) == 0
    saved = np.load(tmp_path / "errors.npz")
    assert saved["errors"].shape == (4, 2, 30)  # 2 bases x 2 orders
    assert list(saved["bases"]) == ["polynomial", "polynomial", "fourier", "fourier"]
    assert list(saved["orders"]) == [2, 3, 2, 3]
    assert (tmp_path / "learning_curves.png").stat().st_size > 0
