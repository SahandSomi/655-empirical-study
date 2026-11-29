"""Maze (Sutton & Barto, Example 8.1; the maze of Figures 8.2-8.3) under the equiprobable random policy.

The layout and gamma are set in configs/env/maze.toml; by default it is the book's maze below.
The maze is a 6 x 9 grid with seven wall cells. Each step the agent moves up, down, left or right,
each with probability 1/4. A move into a wall or off the grid leaves it where it is. Reaching the
goal G ends the episode with reward +1; every other reward is 0. Values are discounted with
gamma = 0.95, as in the book.

        0 1 2 3 4 5 6 7 8
     0  . . . . . . . # G
     1  . . # . . . . # .
     2  S . # . . . . # .
     3  . . # . . . . . .
     4  . . . . . # . . .
     5  . . . . . . . . .

States are numbers, as in the random walk, so the same feature maps and agents work here:

- 1..46 are the free, non-goal cells in row-major order
- 0 is the goal (terminal)

Arrays indexed by state number have length 47; index 0 (the goal) has value 0 and mu = 0.
"""

from __future__ import annotations

import numpy as np

from configs import load_env_config

# The layout and discount factor come from configs/env/maze.toml.
CONFIG = load_env_config("maze")
ROWS, COLS = CONFIG["rows"], CONFIG["cols"]
START = tuple(CONFIG["start"])
GOAL = tuple(CONFIG["goal"])
WALLS = set(tuple(wall) for wall in CONFIG["walls"])
GAMMA = CONFIG["gamma"]
ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right

for _name, (_r, _c) in (("start", START), ("goal", GOAL)):
    if not (0 <= _r < ROWS and 0 <= _c < COLS) or (_r, _c) in WALLS:
        raise ValueError(f"{_name} {(_r, _c)} in configs/env/maze.toml is a wall or off the grid")
if START == GOAL:
    raise ValueError("start and goal in configs/env/maze.toml must differ")

# Free non-goal cells in row-major order; CELLS[s - 1] is the cell of state s.
CELLS = tuple((r, c) for r in range(ROWS) for c in range(COLS) if (r, c) not in WALLS and (r, c) != GOAL)
N_STATES = len(CELLS)
_STATE_OF = {cell: s for s, cell in enumerate(CELLS, start=1)}
_STATE_OF[GOAL] = 0


def state_of(cell: tuple[int, int]) -> int:
    """Return the state number of a free cell (0 for the goal).

    Args:
        cell (tuple[int, int]): The (row, column) of the cell.

    Raises:
        ValueError: If the cell is a wall or off the grid.

    Returns:
        int: The state number corresponding to the cell (0 for the goal).
    """
    try:
        return _STATE_OF[cell]
    except KeyError:
        raise ValueError(f"{cell} is a wall or off the grid") from None


def cell(state: int) -> tuple[int, int]:
    """Return the (row, column) of a state (GOAL for state 0).

    Args:
        state (int): The state number.

    Raises:
        ValueError: If the state is not in 0..N_STATES.

    Returns:
        tuple[int, int]: The (row, column) of the state (GOAL for state 0).
    """
    if state == 0:
        return GOAL
    if not 1 <= state <= N_STATES:
        raise ValueError(f"state must be in 0..{N_STATES}, got {state}")
    return CELLS[state - 1]


def move(from_cell: tuple[int, int], action: tuple[int, int]) -> tuple[int, int]:
    """Return the cell reached by taking ``action`` from ``from_cell``; blocked moves stay put.

    Args:
        from_cell (tuple[int, int]): The (row, column) of the starting cell.
        action (tuple[int, int]): The (row, column) offset representing the action.

    Returns:
        tuple[int, int]: The (row, column) of the resulting cell.
    """
    r, c = from_cell[0] + action[0], from_cell[1] + action[1]
    if not (0 <= r < ROWS and 0 <= c < COLS) or (r, c) in WALLS:
        return from_cell
    return (r, c)


# _NEXT[s - 1, a] is the state reached from state s with action a.
_NEXT = np.array([[state_of(move(c, a)) for a in ACTIONS] for c in CELLS])


class Maze:
    """Sampler for the maze under the random policy.

    The maze has a start state and a goal state. The agent takes random actions until it reaches the goal.

    ``reset()`` returns the start state; ``step()`` picks a random action and returns
    ``(next_state, reward, terminated)``.
    """

    n_states = N_STATES
    start_state = state_of(START)

    def __init__(self, seed: int | None = None) -> None:
        """Initialize the maze sampler with an optional random seed.

        Args:
            seed (int | None, optional): The random seed for reproducibility. Defaults to None.
        """
        self.rng = np.random.default_rng(seed)
        self.state: int | None = None
        self.terminated = True

    def reset(self, seed: int | None = None) -> int:
        """Start a new episode at the start state and return the start state.

        Args:
            seed (int | None, optional): The random seed for reproducibility. Defaults to None.

        Returns:
            int: The start state.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.start_state
        self.terminated = False
        return self.state

    def step(self) -> tuple[int, float, bool]:
        """Take one random action from the current state and return the resulting state, reward, and termination status.

        Raises:
            RuntimeError: If the episode has terminated and reset() has not been called.

        Returns:
            tuple[int, float, bool]: A tuple containing the next state, the reward, and a boolean indicating if the episode has terminated.
        """
        if self.terminated:
            raise RuntimeError("Episode has terminated; call reset() first.")
        self.state = int(_NEXT[self.state - 1, self.rng.integers(len(ACTIONS))])
        if self.state == 0:
            self.terminated = True
            return 0, 1.0, True
        return self.state, 0.0, False


def transition_model() -> tuple[np.ndarray, np.ndarray]:
    """Random-policy dynamics between non-terminal states.

    Returns:
        tuple[np.ndarray, np.ndarray]: P of shape (N_STATES, N_STATES) with P[i, j] the probability
            of moving from state i + 1 to state j + 1, and r of shape (N_STATES,) with the expected
            reward of one step (the probability of reaching the goal).
    """
    P = np.zeros((N_STATES, N_STATES))
    r = np.zeros(N_STATES)
    p = 1.0 / len(ACTIONS)
    for i, row in enumerate(_NEXT):
        for nxt in row:
            if nxt == 0:
                r[i] += p
            else:
                P[i, nxt - 1] += p
    return P, r


def true_values(gamma: float = GAMMA) -> np.ndarray:
    """Compute the true state values under the random policy by solving the linear system (I - gamma P) v = r.

    Args:
        gamma (float, optional): The discount factor. Defaults to GAMMA.

    Raises:
        ValueError: If gamma is not in the range [0, 1).

    Returns:
        np.ndarray: The true state values, with length N_STATES + 1 and the goal state (index 0) having value 0.
    """
    if not 0 <= gamma < 1:
        raise ValueError(f"gamma must be in [0, 1); with gamma = 1 every state is worth 1, got {gamma}")
    P, r = transition_model()
    values = np.zeros(N_STATES + 1)
    values[1:] = np.linalg.solve(np.eye(N_STATES) - gamma * P, r)
    return values


def state_distribution(gamma: float = GAMMA) -> np.ndarray:
    """On-policy distribution mu (Sutton & Barto, Eq. 9.2-9.3), with discounting as soft termination.

    Solves eta = h + gamma P^T eta, where h puts every episode's start at S, then normalizes.
    Length N_STATES + 1; the goal (index 0) has mu = 0.

    Args:
        gamma (float, optional): The discount factor. Defaults to GAMMA.

    Returns:
        np.ndarray: The on-policy state distribution, with length N_STATES + 1 and the goal state (index 0) having mu = 0.
    """
    P, _ = transition_model()
    h = np.zeros(N_STATES)
    h[state_of(START) - 1] = 1.0
    eta = np.linalg.solve(np.eye(N_STATES) - gamma * P.T, h)
    mu = np.zeros(N_STATES + 1)
    mu[1:] = eta / eta.sum()
    
    return mu


def coordinates() -> np.ndarray:
    """Compute the normalized coordinates of each state in the maze.

    Returns:
        np.ndarray: An array of shape (N_STATES, 2) containing the (x, y) coordinates of each state, normalized to [0, 1].
    """
    return np.array([(c / (COLS - 1), r / (ROWS - 1)) for r, c in CELLS])
