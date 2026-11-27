import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported

import numpy as np
import pytest

from agents import GradientMC, run_episode
from env.random_walk import RandomWalk, state_distribution, true_values
from experiments import gradient_mc_random_walk, rms_value_error
from experiments.gradient_mc_random_walk import run_gradient_mc
from features import StateAggregation

SMALL_N, SMALL_R, SMALL_GROUPS = 20, 4, 4  # small walk: about 17 steps per episode


def feed(agent, states, rewards):
    """Give the agent one episode: states S_0..S_{T-1} and rewards R_1..R_T."""
    agent.start(states[0])
    for reward, state in zip(rewards[:-1], states[1:]):
        agent.step(reward, state)
    agent.end(rewards[-1])


def tabular_agent(alpha=0.5, gamma=1.0):
    return GradientMC(StateAggregation(n_states=4, n_groups=4), alpha=alpha, gamma=gamma)


@pytest.fixture(scope="module")
def small_walk():
    features = StateAggregation(SMALL_N, SMALL_GROUPS)
    return features, true_values(SMALL_N, SMALL_R), state_distribution(SMALL_N, SMALL_R)


def run_small(small_walk, seed, episodes=300, alpha=0.01, progress=None):
    features, v_true, mu = small_walk
    return run_gradient_mc(
        features, alpha, episodes, seed, v_true, mu, n_states=SMALL_N, step_range=SMALL_R, progress=progress
    )


# --- agent --------------------------------------------------------------------


def test_update_matches_hand_computation():
    agent = tabular_agent()
    feed(agent, states=[2, 3], rewards=[0, 1])
    # G_0 = G_1 = 1, and each visited state moves halfway from 0 towards 1.
    np.testing.assert_allclose(agent.w, [0, 0.5, 0.5, 0])
    assert agent.value(2) == 0.5


def test_updates_within_an_episode_are_applied_in_order():
    agent = tabular_agent()
    feed(agent, states=[2, 2], rewards=[0, 1])
    # t = 0: 0 + 0.5 * (1 - 0) = 0.5; t = 1 starts from that: 0.5 + 0.5 * (1 - 0.5) = 0.75.
    np.testing.assert_allclose(agent.w, [0, 0.75, 0, 0])


def test_discounted_returns():
    agent = tabular_agent(gamma=0.5)
    feed(agent, states=[1, 2, 3], rewards=[1, 0, 2])
    # G_2 = 2, G_1 = 0 + 0.5 * 2 = 1, G_0 = 1 + 0.5 * 1 = 1.5; each weight moves halfway to its G.
    np.testing.assert_allclose(agent.w, [0.75, 0.5, 1.0, 0])


def test_step_or_end_outside_an_episode_raises():
    agent = tabular_agent()
    with pytest.raises(RuntimeError):
        agent.step(0.0, 1)
    with pytest.raises(RuntimeError):
        agent.end(0.0)
    feed(agent, [1], [1.0])
    with pytest.raises(RuntimeError):
        agent.end(1.0)  # that episode is already over


def test_invalid_hyperparameters_raise():
    features = StateAggregation(4, 4)
    with pytest.raises(ValueError):
        GradientMC(features, alpha=0)
    with pytest.raises(ValueError):
        GradientMC(features, alpha=0.1, gamma=1.5)


def test_run_episode_is_reproducible_and_only_touches_visited_groups():
    features = StateAggregation(1000, 10)
    weights = []
    for _ in range(2):
        agent = GradientMC(features, alpha=0.1)
        steps = run_episode(RandomWalk(seed=3), agent)
        weights.append(agent.w.copy())
    np.testing.assert_array_equal(weights[0], weights[1])
    assert steps >= 5  # leaving from state 500 takes at least 5 jumps of at most 100

    # Replay the same episode to see which groups were visited.
    env = RandomWalk(seed=3)
    visited = {features.group(env.reset())}
    terminated = False
    while not terminated:
        state, _, terminated = env.step()
        if not terminated:
            visited.add(features.group(state))
    assert set(np.flatnonzero(weights[0])) == visited


def test_converges_to_mu_weighted_average_within_each_group(small_walk):
    # With state aggregation, gradient MC converges to the mu-weighted average of v_pi within each
    # group (Sutton & Barto, Section 9.3). A constant step size keeps w noisy, so compare the
    # average of w over the episodes after a burn-in.
    features, v_true, mu = small_walk
    x = features.matrix()
    target = x.T @ (mu[1:-1] * v_true[1:-1]) / (x.T @ mu[1:-1])

    env = RandomWalk(n_states=SMALL_N, step_range=SMALL_R, seed=0)
    agent = GradientMC(features, alpha=0.005)
    burn_in, episodes = 1000, 10_000
    total = np.zeros(SMALL_GROUPS)
    for episode in range(episodes):
        run_episode(env, agent)
        if episode >= burn_in:
            total += agent.w
    np.testing.assert_allclose(total / (episodes - burn_in), target, atol=0.06)


# --- metric -------------------------------------------------------------------


def test_rms_value_error():
    v = np.array([0.0, -0.5, 0.2, 0.9, 0.0])
    mu = np.array([0.0, 0.2, 0.5, 0.3, 0.0])  # terminals at both ends
    assert rms_value_error(v, v, mu) == 0.0
    assert rms_value_error(v + 0.3, v, mu) == pytest.approx(0.3)
    assert rms_value_error([1.0, 0.0], [0.0, 0.0], [0.5, 0.5]) == pytest.approx(np.sqrt(0.5))

    off_at_terminal = v.copy()
    off_at_terminal[0] = 5.0
    assert rms_value_error(off_at_terminal, v, mu) == 0.0  # mu = 0 there
    with pytest.raises(ValueError):
        rms_value_error(v[1:], v, mu)


# --- one run of the experiment --------------------------------------------------


def test_run_records_every_episode(small_walk):
    features, v_true, mu = small_walk
    reports = []
    r = run_small(small_walk, seed=0, progress=lambda ep, err: reports.append(ep))
    assert r.errors.shape == r.lengths.shape == (300,)
    assert r.alpha == 0.01 and r.seed == 0 and r.w.shape == (SMALL_GROUPS,)
    assert np.all(r.lengths >= 1)
    assert r.errors[-1] == pytest.approx(rms_value_error(features.matrix() @ r.w, v_true[1:-1], mu[1:-1]))
    assert reports == list(range(30, 301, 30))  # every tenth of the run


def test_run_is_reproducible_and_independent_of_other_runs(small_walk):
    a = run_small(small_walk, seed=1)
    run_small(small_walk, seed=2)  # an unrelated run in between must not matter
    b = run_small(small_walk, seed=1)
    np.testing.assert_array_equal(a.errors, b.errors)
    np.testing.assert_array_equal(a.lengths, b.lengths)
    np.testing.assert_array_equal(a.w, b.w)
    assert not np.array_equal(a.errors, run_small(small_walk, seed=2).errors)


def test_run_error_decreases(small_walk):
    features, v_true, mu = small_walk
    initial = rms_value_error(np.zeros(SMALL_N), v_true[1:-1], mu[1:-1])  # error of w = 0
    r = run_small(small_walk, seed=0, episodes=2000, alpha=0.005)
    first, last = r.errors[:200].mean(), r.errors[-200:].mean()
    assert last < first
    assert last < 0.6 * initial


def test_run_rejects_features_for_a_different_walk(small_walk):
    _, v_true, mu = small_walk
    with pytest.raises(ValueError):
        run_gradient_mc(StateAggregation(1000, 10), 0.01, 10, 0, v_true, mu, n_states=SMALL_N, step_range=SMALL_R)


@pytest.mark.parametrize("features", ["aggregation", "polynomial", "fourier"])
def test_experiment_script_writes_png(tmp_path, capsys, features):
    out = tmp_path / "gradient_mc.png"
    args = ["--features", features, "--order", "5", "--alpha", "1e-4", "--episodes", "200", "--out", str(out)]
    assert gradient_mc_random_walk.main(args) == 0
    assert out.exists() and out.stat().st_size > 0
    assert "Final RMS value error" in capsys.readouterr().out


def test_fourier_features_learn_on_the_small_walk():
    # Any feature map plugs into the same agent and run; the error should fall over the run.
    from features import FourierBasis

    v_true, mu = true_values(SMALL_N, SMALL_R), state_distribution(SMALL_N, SMALL_R)
    # Dense features see every update, so they need a smaller step size than one-hot groups.
    r = run_gradient_mc(FourierBasis(SMALL_N, order=3), 5e-4, 2000, 0, v_true, mu, n_states=SMALL_N, step_range=SMALL_R)
    assert r.errors[-200:].mean() < 0.5 * r.errors[:20].mean()
