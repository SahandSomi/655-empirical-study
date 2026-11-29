"""Reproducibility and seed independence.

A run's result must depend only on its own (configuration, seed): not on the process it ran in,
the number of workers, the order tasks finished, or which other runs shared the sweep. Different
seeds must give different (independent) runs. The shipped configs must keep tuning seeds
(step-size studies) and evaluation seeds (final comparisons) apart.
"""

import json

import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported

import numpy as np
import pytest

from env.random_walk import state_distribution, true_values
from experiments import compare_bases, compare_results, maze_td_vs_mc
from experiments.config import CONFIG_DIR, EVALUATION_SEED_START, TUNING_SEED_START, load_config
from experiments.parallel import sweep
from experiments.results import MANIFEST
from experiments.runs import MazeConfig, WalkConfig, maze_truth, run_gradient_mc, run_maze, run_random_walk, walk_truth
from features import StateAggregation

SMALL_N, SMALL_R = 20, 4  # small walk: about 17 steps per episode


@pytest.fixture(scope="module")
def small_walk():
    return StateAggregation(SMALL_N, 4), true_values(SMALL_N, SMALL_R), state_distribution(SMALL_N, SMALL_R)


def run_small(small_walk, seed):
    features, v_true, mu = small_walk
    return run_gradient_mc(features, 0.01, 300, seed, v_true, mu, n_states=SMALL_N, step_range=SMALL_R)


# --- one run: same seed, same result; different seed, different result -------------------


def test_walk_run_is_reproducible_and_unaffected_by_other_runs(small_walk):
    a = run_small(small_walk, seed=1)
    run_small(small_walk, seed=2)  # an unrelated run in between must not matter
    b = run_small(small_walk, seed=1)
    np.testing.assert_array_equal(a.errors, b.errors)
    np.testing.assert_array_equal(a.lengths, b.lengths)
    np.testing.assert_array_equal(a.w, b.w)


def test_different_seeds_give_different_walk_runs(small_walk):
    runs = [run_small(small_walk, seed) for seed in (0, 1, 2, 1000, 1001)]
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):
            assert not np.array_equal(runs[i].lengths, runs[j].lengths)


def test_maze_run_is_reproducible_and_seeds_differ():
    v_true, mu = maze_truth()
    config = MazeConfig("td", "fourier", 2, 3e-2)
    a = run_maze(config, 5, 7, v_true, mu)
    run_maze(MazeConfig("mc", "polynomial", 2, 1e-4), 5, 7, v_true, mu)
    np.testing.assert_array_equal(a, run_maze(config, 5, 7, v_true, mu))
    assert not np.array_equal(a, run_maze(config, 5, 8, v_true, mu))


# --- sweeps: results don't depend on workers, order or neighbours -------------------------

WALK_CONFIGS = [
    WalkConfig("aggregation", {"n_groups": 10}, 1e-4),
    WalkConfig("fourier", {"order": 3}, 1e-4),
    WalkConfig("polynomial", {"order": 3}, 1e-3),
]


def test_parallel_walk_sweep_equals_serial_runs_for_any_worker_count():
    seeds, episodes = [0, 1000], 30
    v_true, mu = walk_truth()
    one = sweep(WALK_CONFIGS, seeds, episodes, 1, run_random_walk, v_true, mu)
    three = sweep(WALK_CONFIGS, seeds, episodes, 3, run_random_walk, v_true, mu)
    assert one.shape == (3, 2, episodes)
    np.testing.assert_array_equal(one, three)
    for i, config in enumerate(WALK_CONFIGS):
        for j, seed in enumerate(seeds):
            serial = run_gradient_mc(config.make_features(), config.alpha, episodes, seed, v_true, mu)
            np.testing.assert_array_equal(one[i, j], serial.errors)


def test_run_does_not_depend_on_the_rest_of_the_sweep():
    v_true, mu = walk_truth()
    config, seed, episodes = WALK_CONFIGS[1], 5, 30
    alone = sweep([config], [seed], episodes, 1, run_random_walk, v_true, mu)[0, 0]
    crowd = sweep(WALK_CONFIGS[::-1], [3, seed, 1004], episodes, 3, run_random_walk, v_true, mu)
    np.testing.assert_array_equal(alone, crowd[1, 1])  # same (config, seed), other position and neighbours


def test_parallel_maze_sweep_equals_serial_runs():
    configs = [MazeConfig("td", "fourier", 2, 3e-2), MazeConfig("mc", "polynomial", 2, 1e-4)]
    v_true, mu = maze_truth()
    errors = sweep(configs, [0, 1], 5, 2, run_maze, v_true, mu)
    assert errors.shape == (2, 2, 5)
    for i, config in enumerate(configs):
        for j, seed in enumerate([0, 1]):
            np.testing.assert_array_equal(errors[i, j], run_maze(config, 5, seed, v_true, mu))


# --- seed policy ---------------------------------------------------------------------

TUNING_CONFIGS = ["sweep.toml", "step_size_study.toml", "maze_step_size_study.toml"]
EVALUATION_CONFIGS = ["compare_bases.toml", "maze_td_vs_mc.toml"]


def seed_range(config_file):
    config = load_config(CONFIG_DIR / config_file)
    return set(range(config["seed_start"], config["seed_start"] + config["seeds"]))


def test_shipped_configs_keep_tuning_and_evaluation_seeds_apart():
    tuning = set().union(*(seed_range(f) for f in TUNING_CONFIGS))
    evaluation = set().union(*(seed_range(f) for f in EVALUATION_CONFIGS))
    assert min(tuning) == TUNING_SEED_START and tuning == set(range(30))
    assert min(evaluation) == EVALUATION_SEED_START and evaluation == set(range(1000, 1030))
    assert not tuning & evaluation


def test_seed_start_shifts_the_seeds_and_is_saved(tmp_path):
    args = ["--orders", "2", "--seeds", "3", "--seed-start", "40", "--episodes", "10", "--workers", "2",
            "--out-dir", str(tmp_path)]
    assert compare_bases.main(args) == 0
    np.testing.assert_array_equal(np.load(tmp_path / "errors.npz")["seeds"], [40, 41, 42])
    assert json.loads((tmp_path / MANIFEST).read_text(encoding="utf-8"))["seeds"] == [40, 41, 42]


# --- manifest and result comparison ---------------------------------------------------


def run_maze_script(out_dir, workers):
    args = ["--orders", "1", "--seeds", "2", "--episodes", "4", "--workers", str(workers), "--out-dir", str(out_dir)]
    assert maze_td_vs_mc.main(args) == 0


def test_manifest_records_settings_seeds_git_and_versions(tmp_path):
    run_maze_script(tmp_path, workers=2)
    manifest = json.loads((tmp_path / MANIFEST).read_text(encoding="utf-8"))
    assert manifest["experiment"] == "maze_td_vs_mc" and manifest["results_file"] == "errors.npz"
    assert manifest["arrays"]["errors"] == [4, 2, 4]  # 4 (method, basis) lines x 2 seeds x 4 episodes
    assert manifest["seeds"] == [1000, 1001]
    assert manifest["settings"]["episodes"] == 4 and manifest["settings"]["orders"] == [1]
    assert manifest["settings"]["config"].endswith("maze_td_vs_mc.toml")
    assert set(manifest["git"]) == {"commit", "dirty"}
    assert manifest["env_configs"]["maze"]["gamma"] == 0.95
    assert manifest["env_configs"]["random_walk"]["n_states"] == 1000
    assert {"python", "numpy", "matplotlib", "platform"} <= set(manifest["environment"])
    assert manifest["timing"]["seconds"] >= 0


def test_compare_results_passes_for_reruns_and_catches_differences(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    run_maze_script(a / "maze", workers=1)
    run_maze_script(b / "maze", workers=2)
    assert compare_results.main([str(a), str(b)]) == 0
    assert "Identical" in capsys.readouterr().out

    data = dict(np.load(b / "maze" / "errors.npz"))
    data["errors"][0, 0, 0] += 1e-12  # the smallest change must be caught
    np.savez(b / "maze" / "errors.npz", **data)
    assert compare_results.main([str(a), str(b)]) == 1
    assert "errors" in capsys.readouterr().out
