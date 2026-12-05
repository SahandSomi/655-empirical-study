import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported

from experiments import make_figures, maze_step_size_study, maze_compare_bases


def test_make_figures_draws_pdfs_and_skips_missing_results(tmp_path, capsys):
    curves = tmp_path / "maze"
    assert maze_compare_bases.main(["--orders", "1", "--seeds", "2", "--episodes", "3", "--workers", "2",
                               "--out-dir", str(curves)]) == 0
    step = tmp_path / "maze_step"
    assert maze_step_size_study.main(["--orders", "1", "--alpha-min", "1e-3", "--alpha-max", "1e-2",
                                      "--alphas-per-decade", "1", "--seeds", "2", "--episodes", "3",
                                      "--workers", "2", "--out-dir", str(step)]) == 0

    out = tmp_path / "figures"
    assert make_figures.main(["--compare-bases", str(tmp_path / "missing.npz"),
                              "--compare-bases-tuned", str(tmp_path / "missing.npz"),
                              "--step-size-study", str(tmp_path / "missing.npz"),
                              "--maze", str(curves / "errors.npz"),
                              "--maze-tuned", str(tmp_path / "missing.npz"),
                              "--maze-step-size", str(step / "results.npz"), "--out-dir", str(out),
                              "--png-dir", str(tmp_path / "png")]) == 0
    for name in ("random_walk_true_value.pdf", "maze_learning_curves.pdf", "maze_true_value.pdf", "maze_step_size_auc.pdf"):
        assert (out / name).stat().st_size > 0
    # The same figures as PNGs: next to each results file, and the true values in --png-dir.
    for png in (curves / "learning_curves.png", step / "step_size_auc.png",
                tmp_path / "png" / "random_walk_true_value.png", tmp_path / "png" / "maze_true_value.png"):
        assert png.stat().st_size > 0
    assert not (out / "learning_curves.pdf").exists()
    assert capsys.readouterr().out.count("Skipped") == 4
