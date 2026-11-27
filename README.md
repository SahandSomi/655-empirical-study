# 655 empirical study

An empirical study in reinforcement learning on the **1000-state random walk** from Sutton & Barto
(2018), Example 9.1. The environment's true value function is computed by dynamic programming. A
**gradient Monte Carlo** agent learns an approximation from experience, using linear features:
state aggregation (Figure 9.1), or polynomial and Fourier bases (Figure 9.5). Repeated runs over
seeds, step sizes and feature maps run in parallel processes.

```
configs/                      experiment settings, one TOML file per script (edit these)
  gradient_mc.toml            single run (experiments.gradient_mc_random_walk)
  sweep.toml                  step-size study (experiments.sweep_gradient_mc)
  compare_bases.toml          Fourier vs polynomial (experiments.compare_bases)
env/
  random_walk.py              RandomWalk, transition_model(), true_values(), state_distribution()
  plot_random_walk.py         plots the true value function
features/
  base.py                     FeatureMap interface; TabulatedFeatureMap (x(s) precomputed per state)
  state_aggregation.py        StateAggregation
  polynomial.py               PolynomialBasis
  fourier.py                  FourierBasis
  __init__.py                 make_features(name, ...) picks a feature map by name
agents/
  gradient_mc.py              GradientMC agent (start / step / end)
  loop.py                     run_episode(env, agent)
experiments/
  gradient_mc_random_walk.py  run_gradient_mc(): one seeded run; CLI + Figure 9.1-style plot
  metrics.py                  rms_value_error(): the square root of VE
  sweep_gradient_mc.py        sweep(): (config, seed) runs on a process pool; step-size study CLI
  compare_bases.py            Fourier vs polynomial bases (Figure 9.5)
  config.py                   reads the TOML settings; command-line options override them
tests/                        pytest suite (50 tests, about 14 s)
results/                      generated figures (git-ignored)
requirement.txt               numpy, matplotlib, pytest
pytest.ini                    lets pytest import the packages from the repo root
```

## Setup

Tested with Python 3.11. Run these from the repo root.

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\Activate.ps1
```

```powershell
pip install -r requirement.txt
```

If PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. On macOS or Linux, activate with
`source .venv/bin/activate` instead.

## Run all experiments

Run these from the repo root with the venv active. Each experiment reads its settings from
`configs/` (see [Experiment settings](#experiment-settings-configs)). Times are for 8 CPUs, where the parallel
scripts use 6 processes.

| # | command | what it does | output | time |
|---|---|---|---|---|
| 1 | `python -m pytest` | runs the test suite | | ~15 s |
| 2 | `python -m env.plot_random_walk` | true value v_π by dynamic programming | `results/figures/random_walk_true_value.png` | ~2 s |
| 3 | `python -m experiments.gradient_mc_random_walk` | one 100,000-episode run with state aggregation (Figure 9.1) | `results/figures/gradient_mc_aggregation.png` | ~1 min |
| 4 | `python -m experiments.sweep_gradient_mc` | step-size study: 4 α × 30 seeds | `results/gradient_mc_sweep/aggregation/` | ~1.5 min |
| 5 | `python -m experiments.compare_bases` | Fourier vs polynomial, orders 5/10/20 × 30 seeds (Figure 9.5) | `results/compare_bases/` | ~2.5 min |

All five take about 5 minutes.

**PowerShell.** Run all five in order and stop at the first failure:

```powershell
.venv\Scripts\Activate.ps1
foreach ($module in "pytest", "env.plot_random_walk", "experiments.gradient_mc_random_walk",
                    "experiments.sweep_gradient_mc", "experiments.compare_bases") {
    Write-Host "=== $module"
    python -m $module
    if ($LASTEXITCODE -ne 0) { Write-Host "$module failed"; break }
}
```

**Git Bash (or macOS / Linux).** In Git Bash, activate the venv first; otherwise `python` is not
the venv's Python.

```bash
source .venv/Scripts/activate      # macOS / Linux: source .venv/bin/activate
set -e                             # stop at the first failure
python -m pytest
python -m env.plot_random_walk
python -m experiments.gradient_mc_random_walk
python -m experiments.sweep_gradient_mc
python -m experiments.compare_bases
```

To change what a script runs, edit its file in `configs/`. To run something different once,
add options to the command; they override the config file. For example, a step-size study for
each basis, saved to `results/gradient_mc_sweep/<features>/`:

```bash
python -m experiments.sweep_gradient_mc --features fourier --order 5 --alphas 1e-5 5e-5 1e-4 5e-4
python -m experiments.sweep_gradient_mc --features polynomial --order 5 --alphas 1e-5 5e-5 1e-4 5e-4
```

For a quick check that takes a few seconds, add `--seeds 3 --episodes 500` to the sweep or the
comparison, or `--episodes 500` to the single run.

## The random walk (Example 9.5)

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
seeds = 30
episodes = 5000
```

- **Precedence:** a command-line option, then the config file, then the script's built-in
  fallback. So `--seeds 5` changes one value for one run without editing the file.
- **Other files:** `--config path/to/file.toml` uses a different file. For example, keep a copy
  per study under `configs/`.
- **Typos:** a key the script doesn't know, such as `episode` instead of `episodes`, stops the
  script with an error rather than being silently ignored.
- **Optional settings:** settings with no value (`out`, `out_dir`, `workers`) are commented out.
  Uncomment them to set them.
- **Not configurable:** the walk itself (1000 states, jumps of up to 100) is fixed by
  `N_STATES` and `STEP_RANGE` in `env/random_walk.py`.

The option tables below list each setting's default, which is the value in its config file.

## Experiment

`run_gradient_mc(features, alpha, episodes, seed, v_true, mu)` in
`experiments/gradient_mc_random_walk.py` is one complete run. It builds a fresh environment and
agent, so it depends only on its arguments and the same seed always gives the same result. It
returns a `RunResult` with:

- `errors`: the RMS value error √VE after every episode, where VE = Σ μ(s) (v_π(s) − v̂(s))²
- `lengths`: the number of steps in each episode
- `w`: the final weights

Averaging over seeds and step-size studies are loops over this function:

```python
import numpy as np
from env import state_distribution, true_values
from experiments.gradient_mc_random_walk import run_gradient_mc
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

`sweep(configs, seeds, episodes, workers)` in `experiments/sweep_gradient_mc.py` runs every
(configuration, seed) pair as a separate task on a `multiprocessing.Pool` of (CPU count − 2)
processes, then collects the results into `errors[config, seed, episode]`. A configuration is
`Config(features, params, alpha)`, for example `Config("fourier", {"order": 5}, 5e-5)`, so one
sweep can mix feature maps and step sizes. It uses processes rather than threads, because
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
| `--seeds` | 30 | runs per step size, seeds 0..N−1 |
| `--episodes` | 5000 | episodes per run |
| `--workers` | CPU count − 2 | worker processes |
| `--out-dir` | `results/gradient_mc_sweep/<features>` | output folder |

It writes three files to the output folder:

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
processes. It saves `errors.npz` and `learning_curves.png` to `results/compare_bases/`. In the
plot, colour shows the order and line style shows the basis (solid Fourier, dashed polynomial).
Options: `--orders`, `--alpha-polynomial`, `--alpha-fourier`, `--seeds`, `--episodes`,
`--workers` and `--out-dir`.

| basis | final √VE, order 5 | order 10 | order 20 |
|---|---|---|---|
| Fourier | 0.052 | 0.054 | 0.056 |
| polynomial | 0.130 | 0.123 | 0.119 |

As in the book, Fourier features learn faster and reach a much lower error. Order matters little
here, because the true value is close to linear. Every configuration uses the same seeds, so
they all see the same episodes. That's why the curves wiggle together, and it makes the
comparison between bases fairer.

## Tests

```powershell
python -m pytest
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
- **Runs.** One √VE value is recorded per episode. The same seed gives identical results, and
  other runs don't affect them. The error decreases over a run, with Fourier features too.
- **Configs.** Every shipped config file is valid for its script. Config values are used,
  command-line options override them, and an unknown key is an error.
- **Parallel sweep.** Results from the process pool are identical to the same runs done one
  after another, for all three feature maps.
- **Scripts.** Every script runs with small settings and writes its outputs: the true-value plot,
  single runs with each feature map, the step-size sweep and the basis comparison.

