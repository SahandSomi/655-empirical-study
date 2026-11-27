# 655 empirical study

Environments for an empirical study in reinforcement learning. So far it contains the
**1000-state random walk** from Sutton & Barto (2018), Example 9.1. Its true value function is
computed by dynamic programming, plotted, and checked by a test suite.

```
env/
  random_walk.py        RandomWalk environment, transition_model(), true_values()
  plot_random_walk.py   plots the true value function
tests/
  test_random_walk.py   pytest suite (11 tests, about 2 s)
results/                generated figures (git-ignored)
requirement.txt         numpy, matplotlib, pytest
pytest.ini              lets pytest import env/ from the repo root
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

## Plot

```powershell
python -m env.plot_random_walk
```

This prints a few values and saves the figure to
`results/figures/random_walk_true_value.png`. Use `--out PATH` to save it somewhere else and
`--show` to also open it in a window.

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
- **Plot.** The plot script runs and writes a PNG.

## Reference

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.).
MIT Press. Example 9.1 and Figure 9.1. Free online at
<http://incompleteideas.net/book/the-book-2nd.html>.
