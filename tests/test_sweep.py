import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported

import numpy as np
import pytest

from experiments import compare_bases, maze_step_size_study, maze_compare_bases, step_size_study
from experiments.metrics import auc_and_final, best_step_sizes, log_grid, per_decade, split_summary
from experiments.parallel import sweep
from experiments.runs import WalkConfig, run_random_walk, walk_truth

# Whether parallel runs equal serial runs (and other reproducibility properties) is checked in
# tests/test_reproducibility.py. This file checks the scripts' outputs and the summaries.


def test_compare_bases_script_writes_results_and_plot(tmp_path):
    args = ["--orders", "2", "3", "--seeds", "2", "--episodes", "30", "--workers", "2", "--out-dir", str(tmp_path)]
    assert compare_bases.main(args) == 0
    saved = np.load(tmp_path / "errors.npz")
    assert saved["errors"].shape == (4, 2, 30)  # 2 bases x 2 orders
    assert list(saved["bases"]) == ["polynomial", "polynomial", "fourier", "fourier"]
    assert list(saved["orders"]) == [2, 3, 2, 3]
    np.testing.assert_array_equal(saved["seeds"], [1000, 1001])  # evaluation seeds
    assert (tmp_path / "learning_curves.png").stat().st_size > 0


# --- step-size study --------------------------------------------------------------


def test_log_grid():
    grid = log_grid(1e-5, 1e-3, 10)
    assert len(grid) == 21
    np.testing.assert_allclose(grid[[0, 10, 20]], [1e-5, 1e-4, 1e-3])
    np.testing.assert_allclose(grid[1:] / grid[:-1], 10 ** 0.1)  # evenly spaced on a log scale
    np.testing.assert_allclose(log_grid(1e-5, 1e-3, 1), [1e-5, 1e-4, 1e-3])
    assert per_decade(grid) == 10 and per_decade(log_grid(3e-5, 0.3, 4)) == 4


def test_sweep_summary_matches_full_curves():
    configs = [WalkConfig("fourier", {"order": 3}, 1e-4), WalkConfig("polynomial", {"order": 3}, 3e-4)]
    v_true, mu = walk_truth()
    full = sweep(configs, [0, 1], 40, 2, run_random_walk, v_true, mu)
    summary = sweep(configs, [0, 1], 40, 2, run_random_walk, v_true, mu, summarize=auc_and_final)
    assert summary.shape == (2, 2, 2)
    np.testing.assert_allclose(summary[..., 0], full.mean(axis=2))  # mean over all episodes
    np.testing.assert_allclose(summary[..., 1], full[..., -4:].mean(axis=2))  # mean over the last 10%


def test_split_summary_and_best_step_sizes():
    # 2 lines x 3 alphas x 2 seeds x (auc, final), configs ordered (line, alpha)
    summary = np.arange(2 * 3 * 2 * 2, dtype=float).reshape(6, 2, 2)
    summary[1, :, :] = -1.0  # line 0's best alpha is the middle one for both metrics
    results = split_summary(summary, 2, 3)
    assert results["auc"].shape == results["final"].shape == (2, 3, 2)
    np.testing.assert_array_equal(results["auc"][1, 2], summary[5, :, 0])
    alphas = np.array([1e-3, 1e-2, 1e-1])
    rows = best_step_sizes(results, alphas)
    assert rows[0] == (1e-2, -1.0, 1e-2, -1.0)
    assert rows[1][0] == 1e-3 and rows[1][2] == 1e-3


def test_step_size_study_script_writes_results_and_plots(tmp_path):
    args = ["--orders", "2", "3", "--alpha-min", "1e-4", "--alpha-max", "1e-3", "--alphas-per-decade", "2",
            "--seeds", "2", "--episodes", "30", "--workers", "2", "--out-dir", str(tmp_path)]
    assert step_size_study.main(args) == 0
    saved = np.load(tmp_path / "results.npz")
    assert saved["auc"].shape == saved["final"].shape == (4, 3, 2)  # (basis, order) lines x alphas x seeds
    assert list(saved["bases"]) == ["polynomial", "polynomial", "fourier", "fourier"]
    assert (tmp_path / "step_size_auc.png").stat().st_size > 0
    assert not (tmp_path / "step_size_final.png").exists()  # last-10% errors are saved, not plotted


# --- maze: semi-gradient TD(0), Fourier vs polynomial -------------------------------


def test_maze_script_writes_results_and_plot(tmp_path):
    args = ["--orders", "1", "2", "--seeds", "2", "--episodes", "5", "--workers", "2", "--out-dir", str(tmp_path)]
    assert maze_compare_bases.main(args) == 0
    saved = np.load(tmp_path / "errors.npz")
    assert saved["errors"].shape == (4, 2, 5)  # 2 orders x 2 bases
    assert list(saved["bases"]) == ["polynomial", "fourier", "polynomial", "fourier"]
    assert list(saved["orders"]) == [1, 1, 2, 2]
    np.testing.assert_array_equal(saved["seeds"], [1000, 1001])  # evaluation seeds
    assert (tmp_path / "learning_curves.png").stat().st_size > 0


def test_maze_step_sizes_can_differ_by_order(tmp_path, capsys):
    args = ["--orders", "2", "1", "--alpha-polynomial", "0.02", "0.01", "--alpha-fourier", "0.03",
            "--seeds", "1", "--episodes", "2", "--workers", "1", "--out-dir", str(tmp_path)]
    assert maze_compare_bases.main(args) == 0
    saved = np.load(tmp_path / "errors.npz")
    assert list(saved["orders"]) == [1, 1, 2, 2]  # sorted, but each alpha stays with the order it was given for
    np.testing.assert_allclose(saved["alphas"], [0.01, 0.03, 0.02, 0.03])
    with pytest.raises(SystemExit):
        maze_compare_bases.main(["--orders", "2", "1", "--alpha-fourier", "1", "2", "3", "--seeds", "1",
                                 "--episodes", "2", "--workers", "1", "--out-dir", str(tmp_path)])
    assert "needs 1 value or 2" in capsys.readouterr().err


def test_maze_step_size_study_writes_results_and_plots(tmp_path):
    args = ["--orders", "1", "2", "--alpha-min", "1e-3", "--alpha-max", "1e-1", "--alphas-per-decade", "1",
            "--seeds", "2", "--episodes", "5", "--workers", "2", "--out-dir", str(tmp_path)]
    assert maze_step_size_study.main(args) == 0
    saved = np.load(tmp_path / "results.npz")
    assert saved["auc"].shape == saved["final"].shape == (4, 3, 2)  # (basis, order) lines x alphas x seeds
    assert list(saved["bases"]) == ["polynomial", "polynomial", "fourier", "fourier"]
    assert list(saved["orders"]) == [1, 2, 1, 2]
    np.testing.assert_array_equal(saved["seeds"], [0, 1])  # tuning seeds
    assert (tmp_path / "step_size_auc.png").stat().st_size > 0
    assert not (tmp_path / "step_size_final.png").exists()  # last-10% errors are saved, not plotted
