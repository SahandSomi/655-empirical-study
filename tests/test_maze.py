import matplotlib

matplotlib.use("Agg")  # headless backend; must be set before pyplot is imported

import numpy as np
import pytest

from env import maze
from env.maze import CELLS, GAMMA, GOAL, START, WALLS, Maze, coordinates, state_distribution, state_of, transition_model, true_values


def test_layout_has_46_states_numbered_row_major():
    assert maze.N_STATES == 6 * 9 - len(WALLS) - 1 == 46
    assert state_of(GOAL) == 0
    assert state_of((0, 0)) == 1 and state_of((5, 8)) == 46
    for s, cell in enumerate(CELLS, start=1):
        assert state_of(cell) == s
    for wall in WALLS:
        with pytest.raises(ValueError):
            state_of(wall)
    assert Maze.start_state == state_of(START)


def test_blocked_moves_stay_put_and_goal_ends_the_episode():
    assert maze.move((0, 0), (-1, 0)) == (0, 0)  # off the grid
    assert maze.move((2, 1), (0, 1)) == (2, 1)  # into the wall at (2, 2)
    assert maze.move((2, 1), (0, -1)) == (2, 0)
    env = Maze(seed=0)
    env.reset()
    env.state = state_of((1, 8))  # next to G
    for _ in range(1000):
        state, reward, done = env.step()
        if done:
            break
        assert reward == 0.0
        env.state = state_of((1, 8))
    assert (state, reward, done) == (0, 1.0, True)
    with pytest.raises(RuntimeError):
        env.step()


def test_steps_only_reach_neighbours():
    env = Maze(seed=1)
    prev = env.reset()
    for _ in range(2000):
        state, _, done = env.step()
        (r0, c0), (r1, c1) = CELLS[prev - 1], (CELLS[state - 1] if state else GOAL)
        assert abs(r0 - r1) + abs(c0 - c1) <= 1
        prev = env.reset() if done else state


def test_same_seed_same_episodes():
    def trajectory(seed):
        env, out = Maze(seed=seed), [Maze.start_state]
        env.reset()
        for _ in range(300):
            s, _, done = env.step()
            out.append(s)
            if done:
                env.reset()
        return out

    assert trajectory(3) == trajectory(3)
    assert trajectory(3) != trajectory(4)


def test_transition_model_rows_sum_to_one_with_the_goal():
    P, r = transition_model()
    assert P.shape == (46, 46)
    np.testing.assert_allclose(P.sum(axis=1) + r, 1.0)
    assert set(np.flatnonzero(r) + 1) == {state_of((1, 8))}  # only (1, 8) borders G ((0, 7) is a wall)


def test_true_values_satisfy_the_bellman_equation():
    P, r = transition_model()
    v = true_values()
    assert v.shape == (47,) and v[0] == 0.0
    np.testing.assert_allclose(v[1:], r + GAMMA * P @ v[1:], atol=1e-12)

    w = np.zeros(46)  # iterative policy evaluation agrees
    for _ in range(5000):
        w = r + GAMMA * P @ w
    np.testing.assert_allclose(v[1:], w, atol=1e-10)

    assert np.all((v[1:] > 0) & (v[1:] < 1))
    assert v[state_of((1, 8))] > v[state_of((2, 8))] > v[state_of(START)]
    with pytest.raises(ValueError):
        true_values(gamma=1.0)


def test_true_value_matches_monte_carlo_returns_from_start():
    env, returns = Maze(seed=0), []
    for _ in range(3000):
        env.reset()
        t = 0
        while True:
            _, reward, done = env.step()
            if done:
                returns.append(GAMMA ** t * reward)
                break
            t += 1
    assert abs(np.mean(returns) - true_values()[Maze.start_state]) < 3 * np.std(returns) / np.sqrt(len(returns)) + 1e-4


def test_state_distribution():
    mu = state_distribution()
    assert mu.shape == (47,) and mu[0] == 0.0
    assert np.all(mu >= 0) and mu.sum() == pytest.approx(1.0)
    assert np.argmax(mu) == Maze.start_state  # every episode starts at S, and discounting ends it softly


def test_coordinates_are_in_the_unit_square():
    xy = coordinates()
    assert xy.shape == (46, 2)
    assert xy.min() == 0.0 and xy.max() == 1.0
    np.testing.assert_allclose(xy[state_of(START) - 1], [0.0, 0.4])  # (column / 8, row / 5)


def test_plot_maze(tmp_path):
    from env import plot_maze

    out = tmp_path / "maze.png"
    assert plot_maze.main(["--out", str(out)]) == 0
    assert out.stat().st_size > 0
