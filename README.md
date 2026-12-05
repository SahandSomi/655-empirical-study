# 655 empirical study: polynomial vs Fourier bases

Linear value prediction with polynomial and Fourier features on two tasks from Sutton & Barto (2018):

- **Part 1, reproduction:** gradient Monte Carlo on the **1000-state random walk** (Example 9.1),
  reproducing Figure 9.5.
- **Part 2, extension:** semi-gradient TD(0) on the **maze** of Example 8.1 under the equiprobable
  random policy, with two-dimensional bases and the step size of each basis and order selected by a
  step-size study.

True values come from dynamic programming. Runs over seeds, step sizes and feature maps are run in
parallel processes. The write-up is `report/report.tex`. All results are saved in `results/` and
**committed to git**, so every figure can be redrawn in seconds without rerunning anything.

## Quick start

You need **Python 3.11 or newer** (the code uses `tomllib`). Run every command from the repository root.

**1. Install** into a virtual environment `.venv` with the pinned `requirements.txt`.

With GNU make (Windows: `winget install ezwinports.make`; macOS: `xcode-select --install`; Linux:
your package manager's `make`):

```bash
make install                          # uses python3 (python on Windows)
make install SYSTEM_PYTHON=python3.12 # or pick the interpreter
```

Without make, on Windows (PowerShell or cmd; if `python` is older than 3.11 but the `py` launcher
is installed, use `py -3.11` in its place):

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Without make, on macOS or Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

The Makefile calls `.venv`'s Python directly, so you never need to activate the venv. Without make,
either activate it (`.venv\Scripts\Activate.ps1` on Windows, `source .venv/bin/activate` on
macOS/Linux) and use `python`, or call `.venv\Scripts\python` / `.venv/bin/python` in place of
`python` in the commands below.

**2. Check it works and redraw every figure:**

```bash
make test        # or: python -m pytest                       (about 30 s)
make figures     # or: python -m experiments.make_figures     (seconds; reruns nothing)
```

**3. Build the report:** `make report` (or `python report/build.py`) compiles `report/report.tex`
with `pdflatex` if a LaTeX distribution (MiKTeX, TeX Live) is installed. Otherwise upload the
`report/` folder to Overleaf and compile `report.tex` there.

## Regenerating the plots

`make figures` (`python -m experiments.make_figures`) reads the saved results and redraws every
figure, both as a PDF for the report and as the PNG the experiment script writes:

| figure | report PDF (`report/figures/`) | PNG | from |
|---|---|---|---|
| random-walk true value | `random_walk_true_value.pdf` | `results/figures/random_walk_true_value.png` | computed (no results needed) |
| random-walk learning curves (book's α) | `learning_curves.pdf` | `results/compare_bases/learning_curves.png` | `results/compare_bases/errors.npz` |
| random-walk learning curves (tuned α) | `learning_curves_tuned.pdf` | `results/compare_bases_tuned/learning_curves.png` | `results/compare_bases_tuned/errors.npz` |
| random-walk step-size study | `step_size_auc.pdf` | `results/step_size_study/step_size_auc.png` | `results/step_size_study/results.npz` |
| maze true value and μ | `maze_true_value.pdf` | `results/figures/maze_true_value.png` | computed (no results needed) |
| maze learning curves | `maze_learning_curves.pdf` | `results/maze_compare_bases/learning_curves.png` | `results/maze_compare_bases/errors.npz` |
| maze learning curves (tuned α per order) | `maze_learning_curves_tuned.pdf` | `results/maze_compare_bases_tuned/learning_curves.png` | `results/maze_compare_bases_tuned/errors.npz` |
| maze step-size study | `maze_step_size_auc.pdf` | `results/maze_step_size_study/step_size_auc.png` | `results/maze_step_size_study/results.npz` |

With the pinned versions in `requirements.txt`, a fresh install redraws the committed figures pixel
for pixel; other matplotlib versions give the same plots with slightly different font rendering.
A figure whose results file is missing is skipped with a message naming the experiment to run.
Options such as `--out-dir` and `--compare-bases PATH` redraw from other folders
(`python -m experiments.make_figures --help`); with make, pass them as `make figures ARGS="..."`.

## Rerunning the experiments

Each experiment reads its settings from a TOML file in `configs/` and saves a results file, a
`manifest.json` and its plot in `results/<experiment>/`. Times are the ones recorded in each
`manifest.json`: the comparisons used 6 worker processes on an 8-CPU Windows laptop, the two
step-size studies 62 workers on a 64-CPU Linux machine. On a laptop the step-size studies take hours.

| make target | plain command | what it runs | seeds | time |
|---|---|---|---|---|
| `make compare-bases` | `python -m experiments.compare_bases` | random walk, Fourier vs polynomial, orders 5/10/20, book's α (Figure 9.5) | 1000–1029 | 3 min |
| `make compare-bases-tuned` | `python -m experiments.compare_bases --config configs/compare_bases_tuned.toml` | the same at α near each basis's best (1.89×10⁻⁴ polynomial, 7.54×10⁻⁵ Fourier) | 1000–1029 | 3 min |
| `make step-size-study` | `python -m experiments.step_size_study` | random walk, every basis and order × 31 α from 10⁻⁶ to 10⁻³ | 0–29 | 6 min (62 workers) |
| `make maze-compare-bases` | `python -m experiments.maze_compare_bases` | maze, TD(0), Fourier vs polynomial, orders 5/10/20 | 1000–1029 | 35 min |
| `make maze-compare-bases-tuned` | `python -m experiments.maze_compare_bases --config configs/maze_compare_bases_tuned.toml` | the same with each basis and order at its own best α | 1000–1029 | 31 min |
| `make maze-step-size-study` | `python -m experiments.maze_step_size_study` | maze, every basis and order × 41 normalized α from 3×10⁻⁵ to 0.3 | 0–29 | 2 h (62 workers) |
| `make true-values` | `python -m env.plot_random_walk` and `python -m env.plot_maze` | only the two true-value PNGs | | seconds |

Groups and housekeeping:

| make target | what it does | time |
|---|---|---|
| `make quick` | every experiment and figure with tiny settings into `results/quick/` (a smoke test; the plain commands are in the Makefile) | ~30 s |
| `make fast` | test, true values, the four comparisons, figures | ~75 min |
| `make all` | test, all six experiments, figures | many hours on a laptop |
| `make repro` | only the reproducibility and seed-independence tests | ~10 s |
| `make clean` | delete `results/quick/` | |
| `make clean-all` | delete all of `results/` (restore it with `git checkout -- results`) and every `__pycache__` | |

**Changing settings.** Edit the experiment's file in `configs/`; every setting has a comment. For a
one-off change, give the option on the command line, which overrides the file:
`python -m experiments.compare_bases --seeds 3 --episodes 500 --out-dir results/quick/compare`, or
with make, `make compare-bases ARGS="--seeds 3 --episodes 500 --out-dir results/quick/compare"`.
`--config FILE` uses another TOML file, and `--help` lists each script's options. An unknown key in
a config file is an error, so a typo can't be silently ignored. `--workers` sets the number of
processes (default: CPU count − 2). The environments themselves are defined in
`configs/env/random_walk.toml` and `configs/env/maze.toml`.

## Results

"Final" is the mean √VE over the last 10% of episodes (the last 500 of 5000), and "mean" is the mean
√VE over all episodes, each averaged over 30 seeds. The report discusses these results.

**Random walk, gradient Monte Carlo** (seeds 1000–1029). Book's α = 10⁻⁴ polynomial, 5×10⁻⁵ Fourier;
tuned α = 1.89×10⁻⁴ and 7.54×10⁻⁵:

| basis | order | final, book's α | mean, book's α | final, tuned α | mean, tuned α |
|---|---|---|---|---|---|
| polynomial | 5 | 0.131 | 0.175 | 0.131 | 0.167 |
| polynomial | 10 | 0.126 | 0.178 | 0.122 | 0.165 |
| polynomial | 20 | 0.121 | 0.175 | 0.125 | 0.164 |
| Fourier | 5 | 0.055 | 0.109 | 0.067 | 0.102 |
| Fourier | 10 | 0.057 | 0.111 | 0.068 | 0.104 |
| Fourier | 20 | 0.059 | 0.112 | 0.070 | 0.105 |

**Random-walk step-size study** (seeds 0–29): the best α by mean √VE is 2.0×10⁻⁴ for every
polynomial order (mean 0.162–0.166) and 7.9×10⁻⁵ for every Fourier order (0.100–0.103).

**Maze, semi-gradient TD(0)** (seeds 1000–1029; normalized α, the agent uses α / E_μ[xᵀx]).
The Part 2 comparison (`make maze-compare-bases-tuned`) uses the best α of each basis and order from
the maze step-size study. The comparison reported in the appendix (`make maze-compare-bases`) uses one
α per basis from an earlier order-20 pilot: 4.75×10⁻³ polynomial and 2.38×10⁻² Fourier.

| basis | order | Part 2 α (tuned) | final, Part 2 | final, appendix (pilot α) |
|---|---|---|---|---|
| polynomial | 5 | 5.99×10⁻⁴ | 0.0120 | 0.0120 |
| polynomial | 10 | 1.89×10⁻³ | 0.0072 | 0.0075 |
| polynomial | 20 | 3.00×10⁻³ | 0.0046 | 0.0047 |
| Fourier | 5 | 1.50×10⁻² | 0.0065 | 0.0067 |
| Fourier | 10 | 7.54×10⁻³ | 0.0010 | 0.0018 |
| Fourier | 20 | 7.54×10⁻³ | 0.0009 | 0.0016 |

**Maze step-size study** (seeds 0–29): best mean √VE 0.0123 / 0.0079 / 0.0054 for polynomial orders
5 / 10 / 20 and 0.0069 / 0.0014 / 0.0013 for Fourier. Polynomial orders 10 and 20 diverge (every
seed) from α ≈ 0.12 and 0.038; no Fourier run diverges on the grid.

## Seeds and reproducibility

**Seed policy.** The environment's random number generator is the only source of randomness (the
agents are deterministic), and every run is seeded. Step sizes are chosen on tuning seeds 0–29
(the two step-size studies); every comparison is measured on evaluation seeds 1000–1029. A test
checks that the shipped configs keep the two sets disjoint. Each config has `seeds` (how many) and
`seed_start` (the first); `--seed-start 2000` checks a result on a third, independent set.

**Independent runs.** Each run builds a fresh agent and a freshly seeded environment, so its result
depends only on its (configuration, seed): not on the worker process, the number of workers or
which other runs share the sweep. Within one experiment every configuration uses the same seeds,
so they see the same episodes and the comparison between them is paired.

**Manifests.** Every experiment saves `manifest.json` next to its results: the resolved settings
(config file plus command-line overrides), the seeds, the environment definitions, the git commit
and whether the working tree had uncommitted changes, the Python, numpy and matplotlib versions,
the platform, and the start time and duration.

## Code layout

```
Makefile                      one target per experiment, plus test / figures / report / quick / fast / all (make help)
requirements.txt              pinned versions of every dependency
pytest.ini                    lets pytest import the packages from the repo root
configs/                      every setting, as TOML files (edit these)
  env/random_walk.toml        the walk: n_states, step_range, gamma
  env/maze.toml               the maze: rows, cols, start, goal, walls, gamma
  compare_bases.toml          random walk: Fourier vs polynomial at the book's step sizes
  compare_bases_tuned.toml    the same near each basis's best step size
  step_size_study.toml        random walk: step sizes for every basis and order
  maze_compare_bases.toml     maze: TD(0), Fourier vs polynomial
  maze_compare_bases_tuned.toml  the same with each (basis, order) at its best step size
  maze_step_size_study.toml   maze: step sizes for every basis and order
env/
  random_walk.py              RandomWalk, transition_model(), true_values(), state_distribution()
  maze.py                     Maze, transition_model(), true_values(), state_distribution(), coordinates()
  plot_random_walk.py         plot of the walk's true values
  plot_maze.py                heat maps of the maze's v_π and μ
features/
  base.py                     FeatureMap interface; TabulatedFeatureMap (x(s) precomputed per state)
  polynomial.py, fourier.py   PolynomialBasis, FourierBasis (1D, or kD with coords=)
  __init__.py                 make_features(name, ...) picks a feature map by name
agents/
  base.py                     LinearAgent: weights, v̂, step-size and discount checks
  gradient_mc.py              GradientMC (start / step / end)
  semi_gradient_td.py         SemiGradientTD0 (same interface)
  loop.py                     run_episode(env, agent)
experiments/
  runs.py                     one seeded run: run_random_walk(), run_maze(), WalkConfig, MazeConfig
  parallel.py                 sweep(): every (configuration, seed) pair on a process pool
  metrics.py                  √VE, mean/final summaries, log-spaced step-size grid
  config.py                   reads the TOML settings; shared --seeds / --seed-start / --episodes / --workers / --out-dir
  results.py                  saves each results file with its manifest.json
  compare_bases.py, step_size_study.py, maze_compare_bases.py, maze_step_size_study.py   the experiments
  make_figures.py             redraws every figure from saved results
plotting/
  style.py, curves.py         colours and styling; learning-curve and step-size plots
report/
  report.tex, build.py        the write-up and its build script (make report)
  figures/                    PDFs from make_figures
results/                      saved results, manifests and PNGs (committed)
tests/                        pytest suite
```

A minimal run of the code, the same pieces the experiment scripts use:

```python
from agents import GradientMC, run_episode
from env.random_walk import RandomWalk, state_distribution, true_values
from experiments.metrics import rms_value_error
from features import make_features

env, features = RandomWalk(seed=0), make_features("fourier", 1000, order=5)
agent = GradientMC(features, alpha=5e-5)
for _ in range(1000):
    run_episode(env, agent)
print(rms_value_error(features.matrix() @ agent.w, true_values()[1:-1], state_distribution()[1:-1]))
```

**Algorithms.** Gradient MC updates w ← w + α (G_t − v̂(S_t)) x(S_t) for every step after each
episode (Section 9.3). Semi-gradient TD(0) updates w ← w + α (R + γ v̂(S′) − v̂(S)) x(S) after
every step, with v̂(G) = 0 (Section 9.3). The bases scale states to [0, 1]: x_i = s̃^i and
cos(iπs̃) on the walk, and Π s_j^c_j and cos(π c·s) over c ∈ {0..n}² on the maze, so order n has
(n+1)² features (Section 9.5). Maze step sizes are normalized by E_μ[xᵀx] (Eq. 9.19).

## Tests

`make test` (or `python -m pytest`, about 30 s) checks the environments against their exact models
(transition probabilities, true values from a direct solve, the on-policy distribution against
simulation), the feature maps and agent updates against hand-computed values, every config file
and command-line option, that every script runs with small settings and writes its outputs, and
that `make_figures` redraws the figures. `tests/test_reproducibility.py` (`make repro`) checks that
the same seed gives bit-identical runs, that sweeps give the same results with 1 or 3 workers or
inside a bigger sweep, and that tuning and evaluation seeds stay disjoint.
