# 655 empirical study

An empirical study in reinforcement learning on the **1000-state random walk** from Sutton & Barto
(2018), Example 9.1. The environment's true value function is computed by dynamic programming. A
**gradient Monte Carlo** agent learns an approximation from experience, using linear features:
state aggregation (Figure 9.1), or polynomial and Fourier bases (Figure 9.5). Repeated runs over
seeds, step sizes and feature maps run in parallel processes.

A second problem, the **Dyna Maze** (Example 8.1) under the equiprobable random policy, compares
**semi-gradient TD(0)** with gradient MC using 2D Fourier and polynomial bases.

```
Makefile                      one target per experiment, plus test / quick / fast / all / repro / figures (make help)
configs/                      every setting, as TOML files (edit these)
  __init__.py                 load_config(), load_env_config()
  env/random_walk.toml        the walk: n_states, step_range, gamma (read by env/random_walk.py)
  env/maze.toml               the maze: rows, cols, start, goal, walls, gamma (read by env/maze.py)
  gradient_mc.toml            single run (experiments.gradient_mc_random_walk)
  sweep.toml                  step-size study for one feature map (experiments.sweep_gradient_mc)
  compare_bases.toml          Fourier vs polynomial (experiments.compare_bases)
  step_size_study.toml        step sizes for every basis and order (experiments.step_size_study)
  maze_td_vs_mc.toml          maze: TD(0) vs gradient MC (experiments.maze_td_vs_mc)
  maze_step_size_study.toml   maze: step sizes at one order (experiments.maze_step_size_study)
env/
  random_walk.py              RandomWalk, transition_model(), true_values(), state_distribution()
  plot_random_walk.py         plots the true value function
  maze.py                     Maze (random policy), transition_model(), true_values(), state_distribution(), coordinates()
  plot_maze.py                heat maps of the maze's v_π and μ
features/
  base.py                     FeatureMap interface; TabulatedFeatureMap (x(s) precomputed per state)
  state_aggregation.py        StateAggregation
  polynomial.py               PolynomialBasis (1D, or kD with coords=)
  fourier.py                  FourierBasis (1D, or kD with coords=)
  __init__.py                 make_features(name, ...) picks a feature map by name
agents/
  base.py                     LinearAgent: weights, v_hat, alpha/gamma checks
  gradient_mc.py              GradientMC agent (start / step / end)
  semi_gradient_td.py         SemiGradientTD0 agent (same interface)
  loop.py                     run_episode(env, agent)
plotting/
  style.py                    palette, axis styling, format_alpha(), format_seeds(), save_figure()
  curves.py                   learning curves, step-size plots, mean_and_ci()
experiments/
  runs.py                     one seeded run: run_gradient_mc(), run_random_walk(), run_maze(), WalkConfig, MazeConfig
  parallel.py                 sweep(): every (config, seed) pair on a process pool
  metrics.py                  rms_value_error() (√VE), auc/final summaries, log-spaced step-size grid
  config.py                   reads the TOML settings; shared --seeds / --seed-start / --episodes / --workers / --out-dir
  results.py                  saves each .npz with a manifest.json (settings, seeds, git commit, versions, timing)
  compare_results.py          checks two result folders hold identical arrays (make repro)
  gradient_mc_random_walk.py  one run + Figure 9.1-style plot
  sweep_gradient_mc.py        step-size study for one feature map
  compare_bases.py            Fourier vs polynomial bases (Figure 9.5)
  step_size_study.py          every basis and order over a log-spaced grid of step sizes
  maze_td_vs_mc.py            maze: semi-gradient TD(0) vs gradient MC, 2D bases
  maze_step_size_study.py     maze: TD(0) and MC over a log-spaced grid of step sizes, one order
  make_figures.py             redraws the report's figures as PDFs from saved results
report/
  report.tex                  the write-up (LaTeX)
  build.py                    compiles report.tex with pdflatex (make report)
  figures/                    PDF figures from experiments.make_figures
tests/                        pytest suite (about 30 s)
results/                      generated results and figures (git-ignored)
requirements.txt              pinned numpy, matplotlib, pytest
pytest.ini                    lets pytest import the packages from the repo root
```

## Setup

Tested with Python 3.11 on Windows; the pinned versions are in `requirements.txt`. Run these from
the repo root. With GNU make installed (on Windows: `winget install ezwinports.make`):

```powershell
make install        # creates .venv and installs requirements.txt
make help           # lists every target
```

The Makefile calls `.venv`'s Python directly, so there is no need to activate the venv. Without make:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. On macOS or Linux, activate with
`source .venv/bin/activate` instead.

## Run all experiments

Each experiment reads its settings from `configs/` (see [Experiment settings](#experiment-settings-configs)).
Times are for 8 CPUs, where the parallel scripts use 6 processes. Every make target is a thin
wrapper over the `python -m` command next to it (run those with the venv active). The seed
columns follow the [seed policy](#seeds-and-reproducibility).

| make target | python command | what it does | seeds | output | time |
|---|---|---|---|---|---|
| `make test` | `python -m pytest` | runs the test suite | | | ~30 s |
| `make true-values` | `python -m env.plot_random_walk` and `python -m env.plot_maze` | true v_π of the walk and of the maze | | `results/figures/` | ~2 s |
| `make single-run` | `python -m experiments.gradient_mc_random_walk` | one 100,000-episode run with state aggregation (Figure 9.1) | 0 | `results/figures/gradient_mc_aggregation.png` | ~1 min |
| `make sweep` | `python -m experiments.sweep_gradient_mc` | step-size study: 4 α × 30 seeds | 0–29 | `results/gradient_mc_sweep/aggregation/` | ~1.5 min |
| `make compare-bases` | `python -m experiments.compare_bases` | Fourier vs polynomial, orders 5/10/20 (Figure 9.5) | 1000–1029 | `results/compare_bases/` | ~2.5 min |
| `make step-size-study` | `python -m experiments.step_size_study` | every basis and order × 31 log-spaced α from 10⁻⁶ to 10⁻³ | 0–29 | `results/step_size_study/` | ~1 h 50 min |
| `make maze-td-vs-mc` | `python -m experiments.maze_td_vs_mc` | maze: TD(0) vs gradient MC, Fourier and polynomial, orders 5/10/20 | 1000–1029 | `results/maze_td_vs_mc/` | ~13 min |
| `make maze-step-size-study` | `python -m experiments.maze_step_size_study` | maze: TD(0) and MC × both bases at order 20 × 41 log-spaced α | 0–29 | `results/maze_step_size_study/` | ~3 h 20 min |

Groups of targets:

| make target | runs | time |
|---|---|---|
| `make quick` | every experiment with tiny settings into `results/quick/` (a smoke test) | ~30 s |
| `make fast` | test, true-values, single-run, sweep, compare-bases, maze-td-vs-mc, figures | ~20 min |
| `make all` | fast, then both step-size studies and the figures again | ~5 h 30 min |
| `make repro` | small compare-bases and maze runs with 1 and with 4 workers, then an exact comparison | ~20 s |
| `make clean` / `make clean-all` | delete `results/quick` and `results/repro` / delete all of `results/` (keeps `report/figures`) | |

make stops at the first failure. To change what a script runs, edit its file in `configs/`. To run
something different once, pass options through `ARGS` (or add them to the `python -m` command);
they override the config file. For example, a step-size study for each basis, saved to
`results/gradient_mc_sweep/<features>/`:

```bash
make sweep ARGS="--features fourier --order 5 --alphas 1e-5 5e-5 1e-4 5e-4"
make sweep ARGS="--features polynomial --order 5 --alphas 1e-5 5e-5 1e-4 5e-4"
```

For a quick check that takes a few seconds, add `--seeds 3 --episodes 500` to the sweep or the
comparison, or `--episodes 500` to the single run.

## Report figures and PDF

After the four experiments the report uses (compare-bases, step-size-study, maze-td-vs-mc and
maze-step-size-study), redraw the report's figures as PDFs (a few seconds, no experiments rerun):

```powershell
make figures        # or: python -m experiments.make_figures
```

This writes `learning_curves.pdf`, `step_size_auc.pdf`, `step_size_final.pdf`,
`maze_true_value.pdf`, `maze_learning_curves.pdf`, `maze_step_size_auc.pdf` and
`maze_step_size_final.pdf` to `report/figures/`. A figure whose results file is missing is
skipped with a message; `maze_true_value.pdf` needs no results. Then `make report` compiles
`report/report.tex` if `pdflatex` is installed (MiKTeX or TeX Live); otherwise upload the
`report/` folder to Overleaf.

## Seeds and reproducibility

**Seed policy.** The environment's random number generator is the only source of randomness (the
agents are deterministic), and every run is seeded. Seeds are split in two sets so that a final
comparison is never measured on the seeds used to tune it:

| purpose | experiments | seeds |
|---|---|---|
| tuning: choosing step sizes | `sweep`, `step-size-study`, `maze-step-size-study` | 0–29 |
| evaluation: final comparisons | `compare-bases`, `maze-td-vs-mc` | 1000–1029 |
| illustration | `single-run` (Figure 9.1) | 0 |

Each config has `seeds` (how many) and `seed_start` (the first), so a run uses seeds
`seed_start .. seed_start + seeds − 1`. `--seed-start` changes it for one run, for example to
check a result on a third, independent seed set: `make compare-bases ARGS="--seed-start 2000"`.
A test checks that the shipped configs keep the two sets disjoint.

**Independent runs.** Each run builds a fresh agent and a freshly seeded environment, so its
result depends only on its own (configuration, seed). It does not depend on the worker process,
the number of workers, the order in which tasks finish, or which other runs share the sweep.
Different seeds give different episodes (numpy's `default_rng` derives independent streams from
each seed). Within one experiment every configuration uses the same seeds (common random numbers),
so they all see the same episodes: their curves wiggle together and the comparison between them is
paired, which makes it fairer.

**Manifests.** Every experiment saves `manifest.json` next to its `.npz`. It records the resolved
settings (config file plus command-line overrides), the seed list, the environment definitions
(`configs/env/*.toml`), the git commit and whether the
working tree had uncommitted changes, the Python, numpy and matplotlib versions, the platform, and
the start time and duration.

**Checks.**
- `make repro` runs a small compare-bases and maze comparison with 1 worker and again with 4, then
  `python -m experiments.compare_results results/repro/a results/repro/b` checks that every array
  is bit-identical (exit status 1 if not).
- `tests/test_reproducibility.py` checks that the same seed gives bit-identical runs (walk and maze)
  and different seeds give different runs. It also checks that sweeps give the same results with 1
  or 3 workers, match serial runs, and don't change when other configurations or seeds are added,
  and that `seed_start` and the manifest work.

## The random walk (Example 9.1)

- States are numbered 1 to 1000, and every episode starts in state 500.
- Each step jumps to one of the 100 states to the left or one of the 100 to the right. All 200
  outcomes have probability 1/200.
- A jump past an edge ends the episode. Ending on the left gives reward −1, ending on the right
  gives +1, and every other step gives 0. Near an edge, the probability of the missing neighbours
  goes to ending on that side, so state 1 ends on the left with probability 0.5.
- The task is undiscounted (γ = 1). There are no actions, so this is a prediction problem.

The two end states are numbered 0 (left) and 1001 (right), so arrays of values can be indexed
directly by state number.

```python
from env import RandomWalk

env = RandomWalk(seed=0)
state = env.reset()            # 500
terminated = False
while not terminated:
    state, reward, terminated = env.step()
```

| argument | default | meaning |
|---|---|---|
| `n_states` | 1000 | number of non-terminal states |
| `step_range` | 100 | largest jump in either direction |
| `start_state` | `n_states // 2` | where every episode starts |
| `seed` | `None` | seed for the random generator |

`reset(seed=...)` reseeds the generator before starting the episode. Calling `step()` after the
episode has ended raises `RuntimeError`.

## True value function

```python
from env import true_values

v = true_values()   # length 1002: v[s] is v_pi(s), and v[0] = v[1001] = 0
```

`true_values()` uses iterative policy evaluation. Starting from V = 0, it repeats the expected
update V ← r + γPV over all states until no value changes by more than `tol` (default 1e-10).
`transition_model()` returns the exact one-step model it uses: the transition matrix `P`
between non-terminal states, the probabilities of ending on each side, and the expected reward
`r`. Both functions take `n_states` and `step_range`, so smaller walks work too.

| state | 1 | 100 | 500 | 501 | 900 | 1000 |
|---|---|---|---|---|---|---|
| v_π(s) | −0.9220 | −0.7542 | −0.0009 | +0.0009 | +0.7520 | +0.9220 |

The values rise almost linearly across the middle and bend within 100 states of each edge,
where a single jump can end the episode. This is the "true value" curve in Figure 9.1.

`state_distribution()` gives the on-policy distribution μ, the fraction of time spent in each
state. It solves η = h + Pᵀη for the expected visits per episode and normalises it. It is indexed
the same way as `true_values()`. An episode lasts 83 steps on average, and one of those is
always the start state, so μ has a narrow spike there: μ(500) ≈ 0.0137, against at most about
0.0017 elsewhere.

## Plot

```powershell
python -m env.plot_random_walk
```

This prints a few values and saves the figure to
`results/figures/random_walk_true_value.png`. Use `--out PATH` to save it somewhere else and
`--show` to also open it in a window.

## Features

Agents estimate values as v̂(s, w) = w · x(s), where x is a feature map. Every feature map
subclasses `features.FeatureMap` and provides:

- `num_features`: the length d of x(s)
- `fm(state)`: x(state) for a non-terminal state 1..n. Terminal states have no features; their value is 0.
- `fm.matrix()`: every x(s) stacked into an n × d array

All three feature maps compute x(s) once for every state and look it up during learning. The
polynomial and Fourier bases first scale the state to s̃ = (s − 1) / 999 ∈ [0, 1].

| name | class | features | count |
|---|---|---|---|
| `aggregation` | `StateAggregation(n_states, n_groups=10)` | 1 for the state's group (1–100, 101–200, …), else 0 | `n_groups` |
| `polynomial` | `PolynomialBasis(n_states, order=5)` | x_i = s̃^i, i = 0..order (Section 9.5.1) | `order + 1` |
| `fourier` | `FourierBasis(n_states, order=5)` | x_i = cos(iπs̃), i = 0..order (Section 9.5.2) | `order + 1` |

Both bases include the constant feature x₀ = 1. Every feature map has a `label`, such as
"Fourier basis (order 5)", which the plots use. To add another, subclass `FeatureMap` (or
`TabulatedFeatureMap`) and register it in `features.FEATURES`.

```python
from features import make_features

fm = make_features("fourier", 1000, order=10)
```

## Gradient Monte Carlo

`GradientMC(features, alpha, gamma=1.0)` is the gradient Monte Carlo algorithm from Section 9.3.
After each episode it computes every return G_t, then for t = 0, 1, …, T−1 in order it updates
w ← w + α (G_t − v̂(S_t, w)) x(S_t). Weights start at zero.

The agent follows the RL-Glue pattern: `start(state)`, `step(reward, state)` for each
non-terminal transition, and `end(reward)` for the last one. `run_episode(env, agent)` drives
one episode and returns its length.

```python
from agents import GradientMC, run_episode
from env import RandomWalk
from features import StateAggregation

env = RandomWalk(seed=0)
agent = GradientMC(StateAggregation(1000, 10), alpha=2e-5)
for _ in range(1000):
    run_episode(env, agent)
agent.values()   # v̂ for states 1..1000
```

## Experiment settings (`configs/`)

Each experiment script reads its settings from a TOML file in `configs/`. To change an
experiment, edit its file; each setting has a comment saying what it does.

```toml
# configs/sweep.toml
features = "aggregation"   # "aggregation", "polynomial" or "fourier"
alphas = [1e-5, 2e-5, 5e-5, 1e-4]
seeds = 30                 # runs per step size
seed_start = 0             # seeds 0..29 (tuning); final comparisons use 1000..1029
episodes = 5000
```

- **Precedence:** a command-line option, then the config file, then the script's built-in
  fallback. So `--seeds 5` changes one value for one run without editing the file.
- **Other files:** `--config path/to/file.toml` uses a different file. For example, keep a copy
  per study under `configs/`.
- **Typos:** a key the script doesn't know, such as `episode` instead of `episodes`, stops the
  script with an error rather than being silently ignored.
- **Checked values:** `seeds`, `episodes` and `workers` must be integers ≥ 1 and `seed_start` ≥ 0,
  whether they come from the file or the command line.
- **Optional settings:** settings with no value (`out`, `out_dir`, `workers`) are commented out.
  Uncomment them to set them.
- **Environments:** `configs/env/random_walk.toml` (1000 states, jumps of up to 100, γ = 1) and
  `configs/env/maze.toml` (grid size, start, goal, walls, γ = 0.95) define the environments. The
  modules read them on import, so a change applies to every experiment and test; a start or goal
  on a wall or off the grid stops the import with an error. These have no command-line options,
  and every manifest records the values in use. The agents have no settings of their own: the step
  size comes from the experiment config and γ from the environment config.

The option tables below list each setting's default, which is the value in its config file.

## Experiment

`run_gradient_mc(features, alpha, episodes, seed, v_true, mu)` in
`experiments/runs.py` is one complete run. It builds a fresh environment and
agent, so it depends only on its arguments and the same seed always gives the same result. It
returns a `RunResult` with:

- `errors`: the RMS value error √VE after every episode, where VE = Σ μ(s) (v_π(s) − v̂(s))²
- `lengths`: the number of steps in each episode
- `w`: the final weights

Averaging over seeds and step-size studies are loops over this function:

```python
import numpy as np
from env import state_distribution, true_values
from experiments.runs import run_gradient_mc
from features import make_features

v_true, mu = true_values(), state_distribution()
fm = make_features("aggregation", 1000, n_groups=10)
runs = [run_gradient_mc(fm, 2e-5, 5000, seed, v_true, mu) for seed in range(30)]   # about 75 s
mean_curve = np.mean([r.errors for r in runs], axis=0)   # mean √VE after each episode
```

To reproduce Figure 9.1, a single run of 100,000 episodes with α = 2×10⁻⁵ and 10 groups (about
a minute):

```powershell
python -m experiments.gradient_mc_random_walk
```

It prints √VE every 10% of the run and saves `results/figures/gradient_mc_aggregation.png`. The
top panel shows v_π and v̂, and the bottom panel shows μ. The estimate is a staircase that
crosses the true value near the middle of each group, and the two end groups are pulled toward
the middle. With seed 0, the final √VE is 0.0596.

| option | default | meaning |
|---|---|---|
| `--features` | `aggregation` | `aggregation`, `polynomial` or `fourier` |
| `--groups` | 10 | groups for `aggregation` |
| `--order` | 5 | order for `polynomial` and `fourier` |
| `--alpha` | 2e-5 | step size |
| `--episodes` | 100000 | episodes in the run |
| `--seed` | 0 | environment seed |
| `--out` | `results/figures/gradient_mc_<features>.png` | where to save the figure |
| `--show` | off | also open the figure in a window |

### Parallel sweep: seeds × step sizes

`sweep(configs, seeds, episodes, workers, run, v_true, mu)` in `experiments/parallel.py` runs
every (configuration, seed) pair as a separate task on a `multiprocessing.Pool` of `workers`
processes (default CPU count − 2), then collects the results into `errors[config, seed, episode]`.
`run` is one run, `run(config, episodes, seed, v_true, mu) -> errors`: `run_random_walk` takes a
`WalkConfig(features, params, alpha)`, for example `WalkConfig("fourier", {"order": 5}, 5e-5)`, so
one sweep can mix feature maps and step sizes, and `run_maze` takes a `MazeConfig` (both in
`experiments/runs.py`). Passing `summarize=auc_and_final` keeps two numbers per run instead of
the whole curve. It uses processes rather than threads, because
threads can't run pure-Python code in parallel. Parallel results are identical to running the
same seeds one after another; a test checks this.

Its command line is a step-size study for one feature map:

```powershell
python -m experiments.sweep_gradient_mc
python -m experiments.sweep_gradient_mc --features fourier --order 5 --alphas 1e-5 5e-5 1e-4 5e-4
```

| option | default | meaning |
|---|---|---|
| `--features` | `aggregation` | `aggregation`, `polynomial` or `fourier` |
| `--groups` / `--order` | 10 / 5 | feature-map size |
| `--alphas` | 1e-5 2e-5 5e-5 1e-4 | step sizes (up to 7) |
| `--seeds` | 30 | runs per step size |
| `--seed-start` | 0 | first seed: runs use seeds seed_start .. seed_start + seeds − 1 |
| `--episodes` | 5000 | episodes per run |
| `--workers` | CPU count − 2 | worker processes |
| `--out-dir` | `results/gradient_mc_sweep/<features>` | output folder |

It writes four files to the output folder:

- `manifest.json`: how the results were made (see [Seeds and reproducibility](#seeds-and-reproducibility))
- `errors.npz`: `errors[α, seed, episode]`, the √VE after every episode of every run
- `learning_curves.png`: mean √VE per episode for each α, with a 95% confidence band over seeds
- `step_size.png`: each run's mean √VE over all episodes, plotted against α, with 95% CI error bars

The defaults take about 90 s on 6 processes.

### Fourier vs polynomial bases (Figure 9.5)

```powershell
python -m experiments.compare_bases
```

This runs both bases at orders 5, 10 and 20, with the book's settings: α = 10⁻⁴ for polynomials,
5×10⁻⁵ for Fourier, 5,000 episodes and 30 seeds. That's 180 runs, about 2 minutes on 6
processes, on the evaluation seeds 1000–1029. It saves `errors.npz`, `manifest.json` and
`learning_curves.png` to `results/compare_bases/`. In the
plot, each basis and order has its own colour (up to 3 orders, so 6 lines).
Options: `--orders`, `--alpha-polynomial`, `--alpha-fourier`, `--seeds`, `--seed-start`, `--episodes`,
`--workers` and `--out-dir`.

| basis | final √VE, order 5 | order 10 | order 20 |
|---|---|---|---|
| Fourier | 0.055 | 0.057 | 0.058 |
| polynomial | 0.121 | 0.114 | 0.110 |

As in the book, Fourier features learn faster and reach a much lower error. Order matters little
here, because the true value is close to linear. Every configuration uses the same seeds, so
they all see the same episodes. That's why the curves wiggle together, and it makes the
comparison between bases fairer.

### Step-size study

```powershell
python -m experiments.step_size_study
```

This runs every basis and order over a grid of step sizes, evenly spaced on a log scale
(`alpha_min`, `alpha_max` and `alphas_per_decade` in `configs/step_size_study.toml`), with 30 seeds
and 5,000 episodes each. Runs take about 1.2 s each on 6 processes. The default grid, 10⁻⁶ to 10⁻³
at 10 per decade, gives 31 step sizes and 5,580 runs, about 1 h 50 min.
Workers return two numbers per run instead of the whole curve:

- **auc:** mean √VE over all episodes. This rewards learning both fast and well.
- **final:** mean √VE over the last 10% of episodes, which is where the run ended up.

Outputs go to `results/step_size_study/`:

- `results.npz` holds `auc` and `final` with shape (line, α, seed), along with `alphas`, `bases`, `orders`, `seeds` and `episodes`.
- `step_size_auc.png` and `step_size_final.png` plot one line per basis and order, with a 95% CI band and a dot at each line's best α.

The y-axis stops just above the √VE of w = 0 (0.40), so a diverging α leaves the plot.
Options: `--bases`, `--orders`, `--alpha-min`, `--alpha-max`, `--alphas-per-decade`, `--seeds`,
`--seed-start`, `--episodes`, `--workers` and `--out-dir`.

Results for 21 step sizes from 10⁻⁵ to 10⁻³ (3,780 runs, 73 min):

| basis | order | best α (auc) | mean √VE | best α (final) | final √VE |
|---|---|---|---|---|---|
| polynomial | 5 | 2.0×10⁻⁴ | 0.166 | 1.3×10⁻⁴ | 0.131 |
| polynomial | 10 | 2.0×10⁻⁴ | 0.163 | 1.6×10⁻⁴ | 0.122 |
| polynomial | 20 | 2.0×10⁻⁴ | 0.162 | 1.3×10⁻⁴ | 0.121 |
| Fourier | 5 | 7.9×10⁻⁵ | 0.100 | 4.0×10⁻⁵ | 0.055 |
| Fourier | 10 | 7.9×10⁻⁵ | 0.102 | 4.0×10⁻⁵ | 0.058 |
| Fourier | 20 | 7.9×10⁻⁵ | 0.103 | 4.0×10⁻⁵ | 0.060 |

- Every curve is U-shaped and its minimum lies inside the grid.
- Fourier is better than polynomial at every α below about 4×10⁻⁴. Above that, the two bases converge as large steps add noise.
- Fourier's best α is about 2.5–3× smaller than polynomial's, which matches the book's choice of 5×10⁻⁵ and 10⁻⁴.
- Order hardly matters, as in the basis comparison.
- The best α for the final error is smaller than the best α for auc. A small step learns more slowly but settles with less noise.

## Dyna Maze: semi-gradient TD(0) vs gradient MC

**The maze.** This is the maze from Example 8.1 (Figures 8.2–8.3): a 6×9 grid with seven walls,
start S at (2, 0) and goal G at (0, 8). The layout and γ are in `configs/env/maze.toml`.
- The agent follows the equiprobable random policy, so this is a prediction task.
- Each step moves up, down, left or right. A move into a wall or off the grid stays put.
- Reaching G gives +1 and ends the episode. All other rewards are 0, and γ = 0.95, as in the book.
  With γ = 1 every state would be worth exactly 1.
- States are the 46 free non-goal cells, numbered 1..46 row-major, and G is state 0. Arrays
  indexed by state number have length 47, the same convention as the random walk, so the same
  feature maps, agents, `run_episode` and process pool work unchanged.
- Episodes last about 870 steps on average.

```python
from env.maze import Maze, true_values, state_distribution, coordinates
v, mu = true_values(), state_distribution()   # length 47; index 0 is the goal
```

**v_π and μ.**
- v_π solves (I − γP)v = r. It ranges from 0.0014 at S to 0.64 next to G.
- μ solves η = h + γPᵀη, normalized. Following the book's note under Eq. 9.3, discounting counts
  as a kind of termination. μ peaks at S (14%), so the √VE of w = 0 is only 0.018.
- `python -m env.plot_maze` draws both as heat maps on a log colour scale, saved to
  `results/figures/maze_true_value.png`.

**2D features.**
- `PolynomialBasis` and `FourierBasis` take `coords`, an (n_states, k) array in [0, 1]. The maze
  passes (column/8, row/5).
- The features are the book's multi-dimensional forms over every c ∈ {0..n}², which gives (n+1)²
  features:
  - polynomial: Π s_j^c_j
  - Fourier: cos(π c·s)
- Without `coords`, the 1D random-walk features are unchanged.

**Semi-gradient TD(0)** (`agents/semi_gradient_td.py`) has the same `start` / `step` / `end`
interface as `GradientMC`. After every transition it updates
w ← w + α (R + γ v̂(S′) − v̂(S)) x(S), with v̂(G) = 0. Both agents share `LinearAgent`
(`agents/base.py`).

```powershell
python -m experiments.maze_td_vs_mc
```

**Settings.** The script runs both methods with both bases at orders 5, 10 and 20 (36, 121 and 441
features): 30 seeds (evaluation seeds 1000–1029), 1000 episodes and 360 runs, about 13 minutes on 6 processes.
- **Step sizes are normalized.** Each agent uses α / E_μ[xᵀx] (the book's Eq. 9.19). A raw α
  can't suit every order, because ‖x‖² grows with (n+1)²: for Fourier, E_μ[xᵀx] is 21, 69 and
  246 at orders 5, 10 and 20.
- **Choosing α.** One normalized α per method and basis was chosen by a pilot study: 3 seeds, 500
  episodes, 2 per decade from 3×10⁻⁵ to 0.3. Each choice is the best mean √VE over all episodes
  across orders: MC polynomial 10⁻⁴, MC Fourier 3×10⁻³, TD polynomial 3×10⁻³, TD Fourier 3×10⁻².
- **Config.** These values are in `configs/maze_td_vs_mc.toml`. Options: `--bases`, `--orders`,
  `--alpha-mc-polynomial`, `--alpha-mc-fourier`, `--alpha-td-polynomial`, `--alpha-td-fourier`,
  `--seeds`, `--seed-start`, `--episodes`, `--workers` and `--out-dir`.

**Outputs** go to `results/maze_td_vs_mc/`:
- `errors.npz`: shape (config, seed, episode), with `methods`, `bases`, `orders`, `alphas`, `seeds` and `episodes`.
- `learning_curves.png`: one panel per order, with 4 lines each. Each method and basis keeps its
  own colour in every panel.

Final √VE, the mean over the last 100 episodes and 30 seeds (1000–1029):

| method | basis | order 5 | order 10 | order 20 |
|---|---|---|---|---|
| gradient MC | polynomial | 0.0134 | 0.0096 | 0.0075 |
| semi-gradient TD(0) | polynomial | 0.0127 | 0.0083 | 0.0054 |
| gradient MC | Fourier | 0.0082 | 0.0032 | 0.0030 |
| semi-gradient TD(0) | Fourier | 0.0070 | 0.0020 | 0.0018 |

- **TD(0) beats MC.** It ends lower than MC for every basis and order, and is lower for almost
  all of learning. The exceptions are the first 10–41 episodes with Fourier features, and order-5
  polynomial, where the two curves cross back and forth between episodes 37 and 376.
  - TD Fourier first drops below √VE 0.01 at episodes 73, 23 and 24 for orders 5, 10 and 20.
  - MC Fourier gets there at episodes 234, 30 and 26.
  - Episodes are long and returns are noisy, so TD's lower-variance target wins. TD's bias toward
    its fixed point costs little here, because these bases fit v_π closely.
- **Fourier beats polynomial** for both methods, as on the random walk.
- **Order matters here**, unlike on the random walk. Going from order 5 to 10 cuts the Fourier
  error by more than half. Order 5 is too coarse for the sharp rise in v_π next to G.

### Maze step-size study (order 20)

```powershell
python -m experiments.maze_step_size_study
```

This runs both methods with both bases at order 20 (441 features) over 41 normalized step sizes,
3×10⁻⁵ to 0.3 at 10 per decade. Each gets 30 seeds and 1000 episodes: 4,920 runs, which took
3 h 23 min on 6 processes. It records the same two summaries as the random-walk study (auc and
final). The settings are in `configs/maze_step_size_study.toml`. Options: `--bases`, `--order`,
`--alpha-min`, `--alpha-max`, `--alphas-per-decade`, `--seeds`, `--seed-start`, `--episodes`, `--workers` and
`--out-dir`.

Outputs go to `results/maze_step_size_study/`:
- `results.npz` holds `auc` and `final` with shape (line, α, seed), along with `alphas`, `methods`, `bases`, `order`, `seeds` and `episodes`.
- `step_size_auc.png` and `step_size_final.png` plot one line per method and basis, with the legend below the plot.

| method | basis | best α (auc) | mean √VE | best α (final) | final √VE | diverges from |
|---|---|---|---|---|---|---|
| gradient MC | polynomial | 1.5×10⁻⁴ | 0.0087 | 1.2×10⁻⁴ | 0.0074 | 1.9×10⁻³ |
| gradient MC | Fourier | 1.9×10⁻³ | 0.0033 | 7.5×10⁻⁴ | 0.0016 | 6.0×10⁻² |
| semi-gradient TD(0) | polynomial | 4.8×10⁻³ | 0.0067 | 3.0×10⁻³ | 0.0054 | 3.0×10⁻² |
| semi-gradient TD(0) | Fourier | 2.4×10⁻² | 0.0022 | 4.8×10⁻³ | 0.0007 | — |

"Diverges from" is the smallest α where the mean √VE goes above the error of w = 0. For the
polynomial basis, every seed blows up to NaN at the largest 10–11 step sizes. No Fourier run
produces NaN. MC Fourier's error climbs steadily above about 0.01, and TD Fourier stays below the
w = 0 error across the whole grid.

- **The ranking holds when every line gets its own best α.** TD(0) beats MC for both bases, and
  Fourier beats polynomial for both methods. So the learning-curve result isn't caused by the
  fixed α values chosen there.
- **TD(0) tolerates larger steps.** Its best auc α is 13× (Fourier) to 32× (polynomial) larger
  than MC's. That fits its lower-variance target.
- **TD Fourier is the most forgiving.** Its auc stays within 2× of its minimum from 5×10⁻³ to 0.12,
  a range of more than a decade. MC polynomial's good range ends abruptly, and it diverges about
  13× above its best α.
- **The best α for the final error is smaller than the best α for auc**, as on the random walk.
  For TD Fourier it is 5× smaller: settling to 0.0007 costs a slower start.
- **The learning-curve α values sit near these optima.** That experiment used, for order 20,
  MC polynomial 10⁻⁴, MC Fourier 3×10⁻³, TD polynomial 3×10⁻³ and TD Fourier 3×10⁻². Each is
  within a factor of 2 of the best auc α found here.

## Tests

```powershell
make test           # or: python -m pytest
```

The suite checks:

- **Dynamics.** Episodes start at 500. A single step stays within 100 states. Episodes end with
  the right reward on each side. The same seed reproduces the same episode.
- **Model.** Transition probabilities sum to 1, and the probabilities of ending at the edges match
  values worked out by hand. 100,000 sampled steps match the model's probabilities.
- **True value.** The DP result matches a direct solve of (I − P)v = r to within 1e-7. Values
  increase from left to right and are mirror images: v(s) = −v(1001 − s). A 5-state walk
  with jumps of 1 matches its closed form, v(s) = s/3 − 1.
- **State distribution.** μ sums to 1, peaks at the start state, and matches visit frequencies
  from 20,000 simulated episodes.
- **Features.** Group boundaries, uneven splits, one-hot rows, read-only rows, errors for
  terminal states, and the name registry. Polynomial and Fourier values at the ends and middle
  of the walk, order + 1 features with a constant x₀ = 1, and scaling to [0, 1].
- **Gradient MC.** Updates match hand-computed values, including in-order updates when a state
  repeats within an episode, and discounting. On a small walk, the average weights converge to
  the μ-weighted average of v_π within each group, which is where Section 9.3 says gradient MC
  with state aggregation should end up.
- **Runs.** One √VE value is recorded per episode. The error decreases over a run, with Fourier
  features too.
- **Configs.** Every shipped config file is valid for its script. Config values are used,
  command-line options override them, an unknown key is an error, and bad run settings (0 seeds,
  a negative seed_start, fractional episodes) are rejected.
- **Reproducibility and seeds** (`tests/test_reproducibility.py`). The same seed gives bit-identical
  runs on the walk and the maze, whatever other runs happen in between, and different seeds give
  different runs. Sweeps give identical results with 1 or 3 workers, equal serial runs, and give
  a (configuration, seed) the same result alone or inside a bigger sweep. `seed_start` shifts the
  seeds and is saved; the shipped configs keep tuning seeds (0–29) and evaluation seeds
  (1000–1029) disjoint. The manifest records settings, seeds, git state and versions, and
  `compare_results` passes for two reruns and catches a change of 1e-12.
- **Summaries.** Per-run summaries computed in the workers match the summaries of the full curves,
  and the best step size per line is picked correctly.
- **Step-size grid.** 10 per decade from 10⁻⁵ to 10⁻³ gives 21 values, evenly spaced on a log scale.
- **Maze.** 46 states numbered row-major with the goal as 0. Blocked moves stay put, steps only
  reach neighbours, and the goal gives +1 and ends the episode. The model's rows sum to 1, and
  only (1, 8) borders G. v_π satisfies the Bellman equation, matches iterative evaluation, and
  matches discounted Monte Carlo returns from S. μ sums to 1 and peaks at S.
- **2D features.** (order + 1)² features with a bias, hand-checked polynomial and Fourier
  values, 1D `coords` equal to the default, and bad coordinates rejected.
- **Semi-gradient TD(0).** `step` and `end` match hand-computed updates. It learns during the
  episode (MC doesn't). With tabular features on the maze, it gets within 15% of the initial error.
- **Report figures.** `make_figures` writes the four maze PDFs from small maze runs and skips
  results files that are missing.
- **Scripts.** Every script runs with small settings and writes its outputs: the true-value plots,
  single runs with each feature map, the step-size sweep, the basis comparison and the maze comparison.

