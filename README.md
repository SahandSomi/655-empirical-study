# 655 empirical study

An empirical study in reinforcement learning on the **1000-state random walk** from Sutton & Barto
(2018), Example 9.1. The environment's true value function is computed by dynamic programming. A
**gradient Monte Carlo** agent learns an approximation from experience, using linear features.
State aggregation is the feature map for now; polynomial and Fourier bases come next.

```
env/
  random_walk.py              RandomWalk, transition_model(), true_values(), state_distribution()
  plot_random_walk.py         plots the true value function
features/
  base.py                     FeatureMap: the interface every feature map implements
  state_aggregation.py        StateAggregation (placeholder until polynomial / Fourier)
  __init__.py                 make_features(name, ...) picks a feature map by name
agents/
  gradient_mc.py              GradientMC agent (start / step / end)
  loop.py                     run_episode(env, agent)
experiments/
  gradient_mc_random_walk.py  run_gradient_mc(): one seeded run; CLI + Figure 9.1-style plot
  metrics.py                  rms_value_error(): the square root of VE
tests/                        pytest suite (33 tests, about 7 s)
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

`StateAggregation(n_states=1000, n_groups=10)` is the only feature map so far. It splits the
states into contiguous groups (1–100, 101–200, …), and x(s) is 1 for the state's group and 0
elsewhere. It's a placeholder: polynomial and Fourier bases (Section 9.5) will be added as new
subclasses and registered in `features.FEATURES`. The agent and experiment code won't change.

```python
from features import make_features

fm = make_features("aggregation", 1000, n_groups=10)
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
| `--features` | `aggregation` | feature map, from `features.FEATURES` |
| `--groups` | 10 | groups for `aggregation` |
| `--alpha` | 2e-5 | step size |
| `--episodes` | 100000 | episodes in the run |
| `--seed` | 0 | environment seed |
| `--out` | `results/figures/gradient_mc_<features>.png` | where to save the figure |
| `--show` | off | also open the figure in a window |

### Parallel sweep: seeds × step sizes

`experiments/sweep_gradient_mc.py` runs every (α, seed) pair as a separate task on a
`multiprocessing.Pool` of (CPU count − 2) processes, then collects the results and plots them.
It uses processes rather than threads, because threads can't run pure-Python code in parallel.

```powershell
python -m experiments.sweep_gradient_mc
python -m experiments.sweep_gradient_mc --alphas 1e-4 1e-3 1e-2 --seeds 30 --episodes 5000
```

| option | default | meaning |
|---|---|---|
| `--alphas` | 1e-5 2e-5 5e-5 1e-4 | step sizes (up to 7) |
| `--seeds` | 30 | runs per step size, seeds 0..N−1 |
| `--episodes` | 5000 | episodes per run |
| `--groups` | 10 | state-aggregation groups |
| `--workers` | CPU count − 2 | worker processes |
| `--out-dir` | `results/gradient_mc_sweep` | output folder |

It writes three files to the output folder:

- `errors.npz`: `errors[α, seed, episode]`, the √VE after every episode of every run
- `learning_curves.png`: mean √VE per episode for each α, with a 95% confidence band over seeds
- `step_size.png`: each run's mean √VE over all episodes, plotted against α, with 95% CI error bars

The defaults take about 90 s on 6 processes.

Not built yet: polynomial and Fourier bases.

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
  terminal states, and the name registry.
- **Gradient MC.** Updates match hand-computed values, including in-order updates when a state
  repeats within an episode, and discounting. On a small walk, the average weights converge to
  the μ-weighted average of v_π within each group, which is where Section 9.3 says gradient MC
  with state aggregation should end up.
- **Runs.** One √VE value is recorded per episode. The same seed gives identical results, and
  other runs don't affect them. The error decreases over a run.
- **Plots.** Both plot scripts run and write a PNG.

