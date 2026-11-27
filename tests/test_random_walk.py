import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported

import numpy as np
import pytest

from env import plot_random_walk
from env.random_walk import RandomWalk, state_distribution, transition_model, true_values

N = 1000
R = 100


@pytest.fixture(scope="module")
def model():
    return transition_model(N, R)


@pytest.fixture(scope="module")
def values():
    return true_values(N, R)


def run_episode(env, seed=None):
    states = [env.reset(seed=seed)]
    rewards = []
    terminated = False
    while not terminated:
        state, reward, terminated = env.step()
        states.append(state)
        rewards.append(reward)
    return states, rewards


# --- dynamics -----------------------------------------------------------------


def test_reset_starts_in_middle_and_seed_is_reproducible():
    assert RandomWalk(seed=0).reset() == 500

    a = run_episode(RandomWalk(seed=123))
    b = run_episode(RandomWalk(seed=123))
    assert a == b

    env = RandomWalk(seed=1)
    assert run_episode(env, seed=7) == run_episode(env, seed=7)


def test_single_step_from_start_stays_within_range():
    env = RandomWalk(seed=0)
    for _ in range(2000):
        env.reset()
        state, reward, terminated = env.step()
        assert 400 <= state <= 600
        assert state != 500
        assert reward == 0.0
        assert not terminated


def test_episodes_end_with_correct_terminal_reward():
    env = RandomWalk(seed=0)
    for _ in range(200):
        states, rewards = run_episode(env)
        assert all(1 <= s <= N for s in states[:-1])
        assert all(r == 0.0 for r in rewards[:-1])
        assert (states[-1], rewards[-1]) in {(0, -1.0), (N + 1, 1.0)}


def test_step_after_termination_raises():
    env = RandomWalk(seed=0)
    with pytest.raises(RuntimeError):
        env.step()  # never reset
    run_episode(env)
    with pytest.raises(RuntimeError):
        env.step()


# --- model --------------------------------------------------------------------


def test_transition_model_rows_sum_to_one(model):
    P, r, p_left, p_right = model
    assert P.shape == (N, N)
    assert np.all(P >= 0)
    np.testing.assert_allclose(P.sum(axis=1) + p_left + p_right, 1.0, atol=1e-12)
    np.testing.assert_allclose(r, p_right - p_left)
    assert np.all(np.diag(P) == 0)


def test_edge_termination_probabilities(model):
    _, _, p_left, p_right = model
    # index i is state i + 1; from state s <= 100, jumps k >= s terminate on the left.
    assert p_left[0] == pytest.approx(0.5)  # state 1
    assert p_left[49] == pytest.approx(51 / 200)  # state 50
    assert p_left[99] == pytest.approx(1 / 200)  # state 100
    assert p_left[100] == 0.0  # state 101
    # mirror image on the right
    np.testing.assert_allclose(p_right, p_left[::-1])
    assert p_right[499] == 0.0 and p_left[499] == 0.0  # state 500 cannot terminate


def test_sampled_steps_match_model(model):
    P, _, p_left, p_right = model
    start = 30
    n_samples = 100_000
    env = RandomWalk(start_state=start, seed=0)

    counts = np.zeros(N + 2)
    for _ in range(n_samples):
        env.reset()
        next_state, _, _ = env.step()
        counts[next_state] += 1
    freq = counts / n_samples

    assert freq[0] == pytest.approx(p_left[start - 1], abs=0.01)  # 71/200
    assert freq[N + 1] == p_right[start - 1] == 0.0
    np.testing.assert_allclose(freq[1:-1], P[start - 1], atol=0.0015)
    assert np.all(freq[1:-1][P[start - 1] == 0] == 0)  # no impossible transitions


# --- true value ---------------------------------------------------------------


def test_true_values_match_linear_solve(model, values):
    P, r, _, _ = model
    exact = np.linalg.solve(np.eye(N) - P, r)
    np.testing.assert_allclose(values[1:-1], exact, atol=1e-7)


def test_true_values_properties(values):
    assert values.shape == (N + 2,)
    assert values[0] == 0.0 and values[-1] == 0.0
    v = values[1:-1]
    assert np.all((v > -1) & (v < 1))
    assert np.all(np.diff(v) > 0)  # strictly increasing left to right
    np.testing.assert_allclose(v, -v[::-1], atol=1e-8)  # v(s) = -v(n + 1 - s)
    assert values[500] < 0 < values[501]


def test_true_values_small_walk_matches_closed_form():
    # With step_range=1 this is the classic +-1 random walk: v(s) = 2s / (n + 1) - 1.
    values = true_values(n_states=5, step_range=1)
    np.testing.assert_allclose(values, [0, -2 / 3, -1 / 3, 0, 1 / 3, 2 / 3, 0], atol=1e-8)


# --- state distribution -------------------------------------------------------


def test_state_distribution_properties():
    mu = state_distribution(N, R)
    assert mu.shape == (N + 2,)
    assert mu[0] == 0.0 and mu[-1] == 0.0
    assert mu.sum() == pytest.approx(1.0)
    assert np.all(mu[1:-1] > 0)
    assert np.argmax(mu) == 500  # the start state is visited most


def test_state_distribution_matches_simulated_visits():
    n, r = 20, 4
    mu = state_distribution(n, r)
    env = RandomWalk(n_states=n, step_range=r, seed=0)
    counts = np.zeros(n + 2)
    for _ in range(20_000):
        states, _ = run_episode(env)
        np.add.at(counts, states[:-1], 1)  # every non-terminal state visited in the episode
    np.testing.assert_allclose(counts / counts.sum(), mu, atol=0.005)


# --- visualisation ------------------------------------------------------------


def test_plot_writes_png(tmp_path, capsys):
    out = tmp_path / "true_value.png"
    assert plot_random_walk.main(["--out", str(out)]) == 0
    assert out.exists() and out.stat().st_size > 0
    assert "v( 500)" in capsys.readouterr().out
