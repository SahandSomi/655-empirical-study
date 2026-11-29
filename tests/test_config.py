import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported

import argparse

import numpy as np
import pytest

from experiments import (compare_bases, gradient_mc_random_walk, maze_step_size_study, maze_td_vs_mc,
                         step_size_study, sweep_gradient_mc)
from experiments.config import CONFIG_DIR, add_run_args, load_config, seed_list

SCRIPTS = [
    (gradient_mc_random_walk, "gradient_mc.toml"),
    (sweep_gradient_mc, "sweep.toml"),
    (compare_bases, "compare_bases.toml"),
    (step_size_study, "step_size_study.toml"),
    (maze_td_vs_mc, "maze_td_vs_mc.toml"),
    (maze_step_size_study, "maze_step_size_study.toml"),
]


@pytest.mark.parametrize("script, config_file", SCRIPTS)
def test_shipped_configs_are_valid(script, config_file, capsys):
    assert load_config(CONFIG_DIR / config_file)  # parses and isn't empty
    with pytest.raises(SystemExit) as exit_info:
        script.main(["--help"])  # reads the default config and checks every key is known
    assert exit_info.value.code == 0
    assert config_file in capsys.readouterr().out


def write_config(path, text):
    path.write_text(text, encoding="utf-8")
    return str(path)


def test_config_values_are_used_and_command_line_overrides_them(tmp_path):
    config = write_config(tmp_path / "small.toml", f"""
orders = [2, 3]
seeds = 2
seed_start = 7
episodes = 20
workers = 2
out_dir = "{(tmp_path / 'out').as_posix()}"
""")
    assert compare_bases.main(["--config", config]) == 0
    saved = np.load(tmp_path / "out" / "errors.npz")
    assert saved["errors"].shape == (4, 2, 20)
    np.testing.assert_array_equal(saved["seeds"], [7, 8])

    assert compare_bases.main(["--config", config, "--seeds", "3", "--seed-start", "0", "--orders", "2"]) == 0
    saved = np.load(tmp_path / "out" / "errors.npz")
    assert saved["errors"].shape == (2, 3, 20)
    np.testing.assert_array_equal(saved["seeds"], [0, 1, 2])


def test_unknown_config_key_is_an_error(tmp_path, capsys):
    config = write_config(tmp_path / "typo.toml", "alphas = [1e-4]\nepisode = 10\n")
    with pytest.raises(SystemExit) as exit_info:
        sweep_gradient_mc.main(["--config", config])
    assert exit_info.value.code == 2
    assert "episode" in capsys.readouterr().err


@pytest.mark.parametrize("text", ["seeds = 0\n", "seed_start = -1\n", "episodes = 2.5\n", "workers = 0\n"])
def test_bad_run_settings_in_a_config_are_errors(tmp_path, capsys, text):
    config = write_config(tmp_path / "bad.toml", text)
    with pytest.raises(SystemExit) as exit_info:
        compare_bases.main(["--config", config])
    assert exit_info.value.code == 2


@pytest.mark.parametrize("option", [["--seeds", "0"], ["--seed-start", "-3"], ["--episodes", "0"]])
def test_bad_run_options_are_errors(capsys, option):
    with pytest.raises(SystemExit) as exit_info:
        compare_bases.main(option)
    assert exit_info.value.code == 2


def test_add_run_args_and_seed_list():
    parser = argparse.ArgumentParser()
    add_run_args(parser, seed_start=1000, episodes=50, out_dir="results/x")
    args = parser.parse_args([])
    assert (args.seeds, args.seed_start, args.episodes, args.out_dir.as_posix()) == (30, 1000, 50, "results/x")
    assert seed_list(args) == list(range(1000, 1030))
    assert seed_list(parser.parse_args(["--seeds", "2", "--seed-start", "5"])) == [5, 6]


def test_env_configs_define_the_environments():
    from configs import ENV_CONFIG_DIR
    from env import maze, random_walk

    walk = load_config(ENV_CONFIG_DIR / "random_walk.toml")
    assert (random_walk.N_STATES, random_walk.STEP_RANGE, random_walk.GAMMA) == (
        walk["n_states"], walk["step_range"], walk["gamma"])
    layout = load_config(ENV_CONFIG_DIR / "maze.toml")
    assert (maze.ROWS, maze.COLS, maze.GAMMA) == (layout["rows"], layout["cols"], layout["gamma"])
    assert maze.START == tuple(layout["start"]) and maze.GOAL == tuple(layout["goal"])
    assert maze.WALLS == {tuple(wall) for wall in layout["walls"]}


@pytest.mark.parametrize("change, message", [
    ({"start": [1, 2]}, "wall or off the grid"),   # start on a wall
    ({"goal": [6, 0]}, "wall or off the grid"),    # goal off the grid
    ({"goal": [2, 0]}, "must differ"),             # goal on the start
])
def test_bad_maze_config_fails_on_import(change, message):
    import subprocess
    import sys
    from pathlib import Path

    # A fresh interpreter, so the patched config doesn't leak into the other tests' env.maze.
    code = ("import configs; real = configs.load_env_config; "
            f"configs.load_env_config = lambda name: {{**real(name), **{change!r}}}; import env.maze")
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
                         capture_output=True, text=True)
    assert out.returncode != 0 and message in out.stderr
