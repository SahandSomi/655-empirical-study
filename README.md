# 655 empirical study

An empirical study in reinforcement learning on the **1000-state random walk** from Sutton & Barto
(2018), Example 9.1. The environment's true value function is computed by dynamic programming. A
**gradient Monte Carlo** agent learns an approximation from experience, using linear features:
polynomial and Fourier bases (Figure 9.5). Repeated runs over
seeds, step sizes and feature maps run in parallel processes.

A second problem, the **maze** (Example 8.1) under the equiprobable random policy, repeats
the Fourier vs polynomial comparison with **semi-gradient TD(0)** and 2D bases.

```
Makefile                      one target per experiment, plus test / quick / fast / all / repro / figures (make help)
configs/                      every setting, as TOML files (edit these)
  __init__.py                 load_config(), load_env_config()
  env/random_walk.toml        the walk: n_states, step_range, gamma (read by env/random_walk.py)
  env/maze.toml               the maze: rows, cols, start, goal, walls, gamma (read by env/maze.py)
  compare_bases.toml          Fourier vs polynomial (experiments.compare_bases)
  compare_bases_tuned.toml    the same at each basis's best step size from the step-size study
  step_size_study.toml        step sizes for every basis and order (experiments.step_size_study)
  maze_compare_bases.toml     maze: TD(0), Fourier vs polynomial (experiments.maze_compare_bases)
  maze_compare_bases_tuned.toml  the same with each (basis, order) at its best step size from the maze step-size study
  maze_step_size_study.toml   maze: step sizes for every basis and order (experiments.maze_step_size_study)
env/
  random_walk.py              RandomWalk, transition_model(), true_values(), state_distribution()
  plot_random_walk.py         plots the true value function
  maze.py                     Maze (random policy), transition_model(), true_values(), state_distribution(), coordinates()
  plot_maze.py                heat maps of the maze's v_π and μ
features/
  base.py                     FeatureMap interface; TabulatedFeatureMap (x(s) precomputed per state)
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
  compare_bases.py            Fourier vs polynomial bases (Figure 9.5)
  step_size_study.py          every basis and order over a log-spaced grid of step sizes
  maze_compare_bases.py       maze: semi-gradient TD(0), Fourier vs polynomial 2D bases
  maze_step_size_study.py     maze: TD(0) with every basis and order over a log-spaced grid of step sizes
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
| `make compare-bases` | `python -m experiments.compare_bases` | Fourier vs polynomial, orders 5/10/20 (Figure 9.5) | 1000–1029 | `results/compare_bases/` | ~2.5 min |
| `make compare-bases-tuned` | `python -m experiments.compare_bases --config configs/compare_bases_tuned.toml` | the same at each basis's best α from step-size-study (1.995×10⁻⁴ polynomial, 7.943×10⁻⁵ Fourier) | 1000–1029 | `results/compare_bases_tuned/` | ~2.5 min |
| `make step-size-study` | `python -m experiments.step_size_study` | every basis and order × 31 log-spaced α from 10⁻⁶ to 10⁻³ | 0–29 | `results/step_size_study/` | ~1 h 50 min |
| `make maze-compare-bases` | `python -m experiments.maze_compare_bases` | maze: semi-gradient TD(0), Fourier vs polynomial, orders 5/10/20 | 1000–1029 | `results/maze_compare_bases/` | ~6 min |
| `make maze-compare-bases-tuned` | `python -m experiments.maze_compare_bases --config configs/maze_compare_bases_tuned.toml` | the same with each (basis, order) at its best normalized α from maze-step-size-study | 1000–1029 | `results/maze_compare_bases_tuned/` | as maze-compare-bases |
| `make maze-step-size-study` | `python -m experiments.maze_step_size_study` | maze: TD(0) × both bases × orders 5/10/20 × 41 log-spaced α | 0–29 | `results/maze_step_size_study/` | > 1 h 40 min (order 20 alone) |

Groups of targets:

| make target | runs | time |
|---|---|---|
| `make quick` | every experiment with tiny settings into `results/quick/` (a smoke test) | ~30 s |
| `make fast` | test, true-values, compare-bases, compare-bases-tuned, maze-compare-bases, maze-compare-bases-tuned, figures | ~15 min |
| `make all` | fast, then both step-size studies and the figures again | ~3 h 45 min |
| `make repro` | the reproducibility and seed-independence tests (`tests/test_reproducibility.py`) | ~10 s |
| `make clean` / `make clean-all` | delete `results/quick` / delete all of `results/` and every `__pycache__` (keeps `report/figures`) | |

make stops at the first failure. To change what a script runs, edit its file in `configs/`. To run
something different once, pass options through `ARGS` (or add them to the `python -m` command);
they override the config file. For example, a quick check that takes a few seconds:

```bash
make compare-bases ARGS="--orders 5 --seeds 3 --episodes 500 --out-dir results/quick/compare"
```

## Report figures and PDF

After the six experiments the report uses (compare-bases, compare-bases-tuned, step-size-study,
maze-compare-bases, maze-compare-bases-tuned and maze-step-size-study), redraw the report's figures as PDFs (a few seconds, no experiments rerun):

```powershell
make figures        # or: python -m experiments.make_figures
```

This writes `random_walk_true_value.pdf`, `learning_curves.pdf`, `learning_curves_tuned.pdf`, `step_size_auc.pdf`,
`maze_true_value.pdf`, `maze_learning_curves.pdf`, `maze_learning_curves_tuned.pdf` and `maze_step_size_auc.pdf` to `report/figures/`. A figure whose results file is missing is
skipped with a message; the two true-value PDFs need no results. Then `make report` compiles
`report/report.tex` if `pdflatex` is installed (MiKTeX or TeX Live); otherwise upload the
`report/` folder to Overleaf.

## Seeds and reproducibility

**Seed policy.** The environment's random number generator is the only source of randomness (the
agents are deterministic), and every run is seeded. Seeds are split in two sets so that a final
comparison is never measured on the seeds used to tune it:

| purpose | experiments | seeds |
|---|---|---|
| tuning: choosing step sizes | `step-size-study`, `maze-step-size-study` | 0–29 |
| evaluation: final comparisons | `compare-bases`, `compare-bases-tuned`, `maze-compare-bases`, `maze-compare-bases-tuned` | 1000–1029 |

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
- `make repro` runs `tests/test_reproducibility.py` (also part of `make test`). It checks that the same seed gives bit-identical runs (walk and maze)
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
from env.random_walk import RandomWalk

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
from env.random_walk import true_values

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

Both feature maps compute x(s) once for every state and look it up during learning. The
polynomial and Fourier bases first scale the state to s̃ = (s − 1) / 999 ∈ [0, 1].

| name | class | features | count |
|---|---|---|---|
| `polynomial` | `PolynomialBasis(n_states, order=5)` | x_i = s̃^i, i = 0..order (Section 9.5.1) | `order + 1` |
| `fourier` | `FourierBasis(n_states, order=5)` | x_i = cos(iπs̃), i = 0..order (Section 9.5.2) | `order + 1` |

Both bases include the constant feature x₀ = 1. To add another, subclass `FeatureMap` (or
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
from env.random_walk import RandomWalk
from features import FourierBasis

env = RandomWalk(seed=0)
agent = GradientMC(FourierBasis(1000, order=5), alpha=5e-5)
for _ in range(1000):
    run_episode(env, agent)
v_hat = agent.features.matrix() @ agent.w   # v̂ for states 1..1000
```

## Experiment settings (`configs/`)

Each experiment script reads its settings from a TOML file in `configs/`. To change an
experiment, edit its file; each setting has a comment saying what it does.

```toml
# configs/compare_bases.toml
orders = [5, 10, 20]       # basis orders; each is run for both bases
alpha_polynomial = 1e-4
alpha_fourier = 5e-5
seeds = 30                 # runs per configuration
seed_start = 1000          # evaluation seeds 1000..1029; step-size studies use 0..29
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
- **Optional settings:** settings with no value (such as `workers`) are commented out.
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
returns the RMS value error √VE after every episode, where VE = Σ μ(s) (v_π(s) − v̂(s))².

Averaging over seeds and step-size studies are loops over this function:

```python
import numpy as np
from env.random_walk import state_distribution, true_values
from experiments.runs import run_gradient_mc
from features import make_features

v_true, mu = true_values(), state_distribution()
fm = make_features("fourier", 1000, order=5)
runs = [run_gradient_mc(fm, 5e-5, 5000, seed, v_true, mu) for seed in range(30)]
mean_curve = np.mean(runs, axis=0)   # mean √VE after each episode
```

### Parallel runs: configurations × seeds

`sweep(configs, seeds, episodes, workers, run, v_true, mu)` in `experiments/parallel.py` runs
every (configuration, seed) pair as a separate task on a `multiprocessing.Pool` of `workers`
processes (default CPU count − 2), then collects the results into `errors[config, seed, episode]`.
`run` is one run, `run(config, episodes, seed, v_true, mu) -> errors`: `run_random_walk` takes a
`WalkConfig(features, params, alpha)`, for example `WalkConfig("fourier", {"order": 5}, 5e-5)`, so
one sweep can mix feature maps and step sizes, and `run_maze` takes a `MazeConfig(basis, order, alpha)` (both in
`experiments/runs.py`). Passing `summarize=auc_and_final` keeps two numbers per run instead of
the whole curve. It uses processes rather than threads, because
threads can't run pure-Python code in parallel. Parallel results are identical to running the
same seeds one after another; a test checks this.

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
- **final:** mean √VE over the last 10% of episodes, which is where the run ended up. It is saved but not plotted.

Outputs go to `results/step_size_study/`:

- `results.npz` holds `auc` and `final` with shape (line, α, seed), along with `alphas`, `bases`, `orders`, `seeds` and `episodes`.
- `step_size_auc.png` plots auc against α, one line per basis and order (mean over seeds, no CI band), with a dot at each line's best α.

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

## Maze: semi-gradient TD(0), Fourier vs polynomial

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
(`agents/base.py`). Every maze experiment uses TD(0); gradient MC is used only on the random walk.

```powershell
python -m experiments.maze_compare_bases
```

**Settings.** The script runs TD(0) with both bases at orders 5, 10 and 20 (36, 121 and 441
features): 30 seeds (evaluation seeds 1000–1029), 1000 episodes and 180 runs, about 6 minutes on 6 processes.
- **Step sizes are normalized.** Each agent uses α / E_μ[xᵀx] (the book's Eq. 9.19). A raw α
  can't suit every order, because ‖x‖² grows with (n+1)²: for Fourier, E_μ[xᵀx] is 21, 69 and
  246 at orders 5, 10 and 20.
- **Choosing α.** One normalized α per basis, each the best mean √VE over all episodes in the maze
  step-size study (order 20, tuning seeds 0–29): polynomial 4.75×10⁻³, Fourier 2.38×10⁻².
- **Config.** These values are in `configs/maze_compare_bases.toml`. Options: `--bases`, `--orders`,
  `--alpha-polynomial`, `--alpha-fourier`, `--seeds`, `--seed-start`, `--episodes`, `--workers` and `--out-dir`.
  Each `alpha_*` is one value for every order or a list with one per order (in the order of `orders`).
- **Tuned run.** `configs/maze_compare_bases_tuned.toml` (`make maze-compare-bases-tuned`) gives each
  (basis, order) its own best normalized α from the full maze step-size study: polynomial
  5.99×10⁻⁴, 1.89×10⁻³, 3.00×10⁻³ and Fourier 1.50×10⁻², 7.54×10⁻³, 7.54×10⁻³ at orders 5, 10, 20,
  on the same evaluation seeds, into `results/maze_compare_bases_tuned/`. When the step size varies
  with order, the plot names it in each legend label. Final √VE (last 500 episodes, 30 seeds),
  Fourier vs polynomial: 0.0065 vs 0.0120, 0.0010 vs 0.0072 and 0.0009 vs 0.0046 at orders 5, 10
  and 20, so tuning widens the gap (1.9×, 7.3× and 5.1×) and lowers the Fourier error most.

**Outputs** go to `results/maze_compare_bases/`:
- `errors.npz`: shape (config, seed, episode), configs ordered (order, basis), with `bases`, `orders`, `alphas`, `seeds` and `episodes`.
- `learning_curves.png`: every curve on one chart, one colour per (basis, order) line, the same
  colours the random-walk figures use for that basis and order, drawn exactly like the random-walk
  learning curves (linear y-axis, legend in the top right).

Final √VE, the mean over the last 100 episodes and 30 seeds (1000–1029); 95% CI half-widths are at most 0.0002:

| basis | order 5 | order 10 | order 20 |
|---|---|---|---|
| polynomial | 0.0138 | 0.0082 | 0.0057 |
| Fourier | 0.0070 | 0.0018 | 0.0016 |

- **Fourier beats polynomial at every order**, as on the random walk, ending 2.0× (order 5), 4.6×
  (order 10) and 3.6× (order 20) lower. Polynomial is lower only for the first 7, 11 and 21
  episodes; after that the Fourier curve stays below for the rest of the run.
  - Fourier first drops below √VE 0.01 at episodes 91, 29 and 30 for orders 5, 10 and 20.
  - Polynomial gets there at episodes 146 (order 10) and 76 (order 20), and never at order 5.
- **It isn't representational.** At order 5 the TD fixed point's √VE is 0.0009 for polynomial and
  0.0062 for Fourier, and at orders 10 and 20 both bases span all 46 states (fixed point = v_π).
  Polynomial is limited by slow learning, matching its far worse conditioning (cond(XᵀDX) about
  10¹¹ vs 10³–10⁴ for Fourier).
- **Order matters here**, unlike on the random walk. Going from order 5 to 10 cuts the Fourier
  error by about 4×; orders 10 and 20 overlap from about episode 130. Each polynomial order
  improves on the last, and polynomial order 20 ends below Fourier order 5. Order 5 is too coarse
  for the sharp rise in v_π next to G.

### Maze step-size study

```powershell
python -m experiments.maze_step_size_study
```

This runs TD(0) with both bases at each order in `orders` (default 5, 10 and 20; (order + 1)² features)
over 41 normalized step sizes, 3×10⁻⁵ to 0.3 at 10 per decade, 30 seeds each. Order 20 alone
(2,460 runs at 1000 episodes) took about 1 h 40 min on 6 processes. It records the same two summaries as the random-walk study (auc and
final). The settings are in `configs/maze_step_size_study.toml`. Options: `--bases`, `--orders`,
`--alpha-min`, `--alpha-max`, `--alphas-per-decade`, `--seeds`, `--seed-start`, `--episodes`, `--workers` and
`--out-dir`.

Outputs go to `results/maze_step_size_study/`:
- `results.npz` holds `auc` and `final` with shape (line, α, seed), along with `alphas`, `bases`, `orders`, `seeds` and `episodes`; line k is basis `bases[k]` at order `orders[k]`.
- `step_size_auc.png` plots auc against α, one line per (basis, order), drawn exactly like the random-walk step-size plot.

Results at order 20:

| basis | best α (auc) | mean √VE | best α (final) | final √VE | diverges from |
|---|---|---|---|---|---|
| polynomial | 4.8×10⁻³ | 0.0067 | 3.0×10⁻³ | 0.0054 | 3.0×10⁻² |
| Fourier | 2.4×10⁻² | 0.0022 | 4.8×10⁻³ | 0.0007 | — |

"Diverges from" is the smallest α where the mean √VE goes above the error of w = 0. For the
polynomial basis, every seed blows up to NaN at the largest step sizes. No Fourier run produces
NaN, and Fourier stays below the w = 0 error across the whole grid.

- **The ranking holds when each basis gets its own best α.** Fourier beats polynomial on both
  summaries, so the learning-curve result isn't caused by the α values chosen there.
- **Fourier tolerates larger steps.** Its best auc α is 5× polynomial's, and its auc stays within
  2× of its minimum from 5×10⁻³ to 0.12, a range of more than a decade.
- **The best α for the final error is smaller than the best α for auc**, as on the random walk.
  For Fourier it is 5× smaller: settling to 0.0007 costs a slower start.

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
- **Features.** Read-only rows, errors for terminal states, and the name registry. Polynomial and Fourier values at the ends and middle
  of the walk, order + 1 features with a constant x₀ = 1, and scaling to [0, 1].
- **Gradient MC.** Updates match hand-computed values, including in-order updates when a state
  repeats within an episode, and discounting. On a small walk, the average weights converge to
  the μ-weighted average of v_π within each group, which is where Section 9.3 says gradient MC
  with one-hot group features (state aggregation) should end up. The agent tests use one-hot
  features from `tests/helpers.py`, whose updates can be checked by hand.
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
  (1000–1029) disjoint. The manifest records settings, seeds, environment definitions, git
  state and versions.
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
  episode (gradient MC doesn't). With tabular features on the maze, it gets within 15% of the initial error.
- **Report figures.** `make_figures` writes the four maze PDFs from small maze runs and the
  random-walk true value, and skips results files that are missing.
- **Scripts.** Every script runs with small settings and writes its outputs: the true-value plots,
  the basis comparison, both step-size studies and the maze basis comparison.

