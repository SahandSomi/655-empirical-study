import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported

import numpy as np
import pytest

from experiments import compare_bases, gradient_mc_random_walk, sweep_gradient_mc
from experiments.config import CONFIG_DIR, load_config

SCRIPTS = [
    (gradient_mc_random_walk, "gradient_mc.toml"),
    (sweep_gradient_mc, "sweep.toml"),
    (compare_bases, "compare_bases.toml"),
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
episodes = 20
workers = 2
out_dir = "{(tmp_path / 'out').as_posix()}"
""")
    assert compare_bases.main(["--config", config]) == 0
    assert np.load(tmp_path / "out" / "errors.npz")["errors"].shape == (4, 2, 20)

    assert compare_bases.main(["--config", config, "--seeds", "3", "--orders", "2"]) == 0
    assert np.load(tmp_path / "out" / "errors.npz")["errors"].shape == (2, 3, 20)


def test_unknown_config_key_is_an_error(tmp_path, capsys):
    config = write_config(tmp_path / "typo.toml", "alphas = [1e-4]\nepisode = 10\n")
    with pytest.raises(SystemExit) as exit_info:
        sweep_gradient_mc.main(["--config", config])
    assert exit_info.value.code == 2
    assert "episode" in capsys.readouterr().err
