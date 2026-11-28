import numpy as np
import pytest

from agents import GradientMC, SemiGradientTD0, run_episode
from env.maze import GAMMA, N_STATES, Maze, state_distribution, true_values
from experiments.metrics import rms_value_error
from features import StateAggregation, TabulatedFeatureMap


def tabular(n):
    return StateAggregation(n_states=n, n_groups=n)  # one-hot features


def test_step_and_end_updates_by_hand():
    features = TabulatedFeatureMap(2, [[1.0, 0.0], [1.0, 1.0]])
    agent = SemiGradientTD0(features, alpha=0.5, gamma=0.9)
    agent.w[:] = [0.2, 0.4]
    agent.start(1)
    agent.step(1.0, 2)
    # delta = 1 + 0.9 * (0.2 + 0.4) - 0.2 = 1.34; w += 0.5 * 1.34 * [1, 0]
    np.testing.assert_allclose(agent.w, [0.87, 0.4])
    agent.end(-1.0)
    # delta = -1 - (0.87 + 0.4) = -2.27; w += 0.5 * -2.27 * [1, 1]
    np.testing.assert_allclose(agent.w, [0.87 - 1.135, 0.4 - 1.135])
    assert agent.value(2) == pytest.approx(agent.w.sum())


def test_learns_during_the_episode_unlike_mc():
    td, mc = SemiGradientTD0(tabular(3), 0.1), GradientMC(tabular(3), 0.1)
    for agent in (td, mc):
        agent.start(1)
        agent.step(1.0, 2)
    assert td.w[0] == pytest.approx(0.1) and not mc.w.any()


def test_calls_outside_an_episode_raise():
    agent = SemiGradientTD0(tabular(3), 0.1)
    with pytest.raises(RuntimeError):
        agent.step(0.0, 1)
    agent.start(1)
    agent.end(0.0)
    with pytest.raises(RuntimeError):
        agent.end(0.0)


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        SemiGradientTD0(tabular(3), alpha=0.0)
    with pytest.raises(ValueError):
        SemiGradientTD0(tabular(3), alpha=0.1, gamma=1.5)


def test_tabular_td_approaches_the_true_maze_values():
    v_true, mu = true_values(), state_distribution()
    agent = SemiGradientTD0(tabular(N_STATES), alpha=0.05, gamma=GAMMA)
    env = Maze(seed=0)
    initial = rms_value_error(np.zeros(N_STATES), v_true[1:], mu[1:])
    for _ in range(300):
        run_episode(env, agent)
    assert rms_value_error(agent.values(), v_true[1:], mu[1:]) < 0.15 * initial
