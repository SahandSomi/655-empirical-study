"""Dyna Maze (Sutton & Barto, Example 8.1; the maze of Figures 8.2-8.3) under the equiprobable random policy.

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

ROWS, COLS = 6, 9
START = (2, 0)
GOAL = (0, 8)
WALLS = frozenset({(1, 2), (2, 2), (3, 2), (4, 5), (0, 7), (1, 7), (2, 7)})
GAMMA = 0.95
ACTIONS = ((-1, 0), (1, 0), (0, -1), (0, 1))  # up, down, left, right

# Free non-goal cells in row-major order; CELLS[s - 1] is the cell of state s.
CELLS = tuple((r, c) for r in range(ROWS) for c in range(COLS) if (r, c) not in WALLS and (r, c) != GOAL)
N_STATES = len(CELLS)
_STATE_OF = {cell: s for s, cell in enumerate(CELLS, start=1)}
_STATE_OF[GOAL] = 0


def state_of(cell: tuple[int, int]) -> int:
    """State number of a free cell (0 for the goal)."""
    try:
        return _STATE_OF[cell]
    except KeyError:
        raise ValueError(f"{cell} is a wall or off the grid") from None


def cell(state: int) -> tuple[int, int]:
    """(row, column) of a state; state 0 is the goal."""
    if state == 0:
        return GOAL
    if not 1 <= state <= N_STATES:
        raise ValueError(f"state must be in 0..{N_STATES}, got {state}")
    return CELLS[state - 1]


def move(from_cell: tuple[int, int], action: tuple[int, int]) -> tuple[int, int]:
    """Cell reached by taking ``action``; blocked moves stay put."""
    r, c = from_cell[0] + action[0], from_cell[1] + action[1]
    if not (0 <= r < ROWS and 0 <= c < COLS) or (r, c) in WALLS:
        return from_cell
    return (r, c)


# NEXT[s - 1, a] is the state reached from state s with action a.
_NEXT = np.array([[state_of(move(c, a)) for a in ACTIONS] for c in CELLS])


class Maze:
    """Sampler for the maze under the random policy.

    ``reset()`` returns the start state; ``step()`` picks a random action and returns
    ``(next_state, reward, terminated)``.
    """

    n_states = N_STATES
    start_state = state_of(START)

    def __init__(self, seed: int | None = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.state: int | None = None
        self.terminated = True

    def reset(self, seed: int | None = None) -> int:
        """Start a new episode at S and return the start state."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.start_state
        self.terminated = False
        return self.state

    def step(self) -> tuple[int, float, bool]:
        """Take one random action and return ``(next_state, reward, terminated)``."""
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
    """v_pi of the random policy, solving (I - gamma P) v = r. Length N_STATES + 1, goal (index 0) = 0."""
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
    """
    P, _ = transition_model()
    h = np.zeros(N_STATES)
    h[state_of(START) - 1] = 1.0
    eta = np.linalg.solve(np.eye(N_STATES) - gamma * P.T, h)
    mu = np.zeros(N_STATES + 1)
    mu[1:] = eta / eta.sum()
    return mu


def coordinates() -> np.ndarray:
    """Every state's (column / 8, row / 5): shape (N_STATES, 2), each coordinate in [0, 1]."""
    return np.array([(c / (COLS - 1), r / (ROWS - 1)) for r, c in CELLS])
