"""The 1000-state random walk (Sutton & Barto, Example 9.1): sampler, exact model, v_pi and mu.

The default size, jump range and discount factor are set in configs/env/random_walk.toml.
"""

from __future__ import annotations

import numpy as np

from configs import load_env_config

CONFIG = load_env_config("random_walk")
N_STATES = CONFIG["n_states"]
STEP_RANGE = CONFIG["step_range"]
GAMMA = CONFIG["gamma"]


def _check_sizes(n_states: int, step_range: int) -> None:
    if n_states < 1:
        raise ValueError(f"n_states must be >= 1, got {n_states}")
    if step_range < 1:
        raise ValueError(f"step_range must be >= 1, got {step_range}")


_check_sizes(N_STATES, STEP_RANGE)  # a bad configs/env/random_walk.toml fails on import


class RandomWalk:
    """Sampler for the random walk.

    ``reset()`` returns the start state; ``step()`` returns
    ``(next_state, reward, terminated)``.
    """

    def __init__(self, n_states: int = N_STATES, step_range: int = STEP_RANGE, start_state: int | None = None,
                 seed: int | None = None) -> None:
        """Initialize the random walk environment.

        Args:
            n_states (int, optional): Number of non-terminal states. Defaults to N_STATES.
            step_range (int, optional): Maximum step size in either direction. Defaults to STEP_RANGE.
            start_state (int | None, optional): Initial state of the walker. Defaults to None.
            seed (int | None, optional): Random seed for reproducibility. Defaults to None.

        Raises:
            ValueError: If n_states or step_range are invalid, or if start_state is out of range.
        """
        _check_sizes(n_states, step_range)

        if start_state is None:
            start_state = n_states // 2 if n_states > 1 else 1

        if not 1 <= start_state <= n_states:
            raise ValueError(f"start_state must be in 1..{n_states}, got {start_state}")

        self.n_states = n_states
        self.step_range = step_range
        self.start_state = start_state
        self.left_terminal = 0
        self.right_terminal = n_states + 1

        self.rng = np.random.default_rng(seed)
        self.state: int | None = None
        self.terminated = True

    def reset(self, seed: int | None = None) -> int:
        """Start a new episode and return the initial state.

        Args:
            seed (int | None, optional): Random seed for reproducibility. Defaults to None.

        Returns:
            int: Initial state of the walker.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = self.start_state
        self.terminated = False
        return self.state

    def step(self) -> tuple[int, float, bool]:
        """Take one random jump in the environment.

        Raises:
            RuntimeError: If the episode has terminated and step() is called before reset().

        Returns:
            tuple[int, float, bool]: A tuple containing the next state, the reward received, and a boolean indicating if the episode has terminated.
        """
        if self.terminated:
            raise RuntimeError("Episode has terminated; call reset() before step().")

        # Draw a jump uniformly from {-step_range, ..., -1, 1, ..., step_range}.
        j = int(self.rng.integers(0, 2 * self.step_range))
        jump = j - self.step_range if j < self.step_range else j - self.step_range + 1
        next_state = self.state + jump

        if next_state < 1:
            next_state, reward, self.terminated = self.left_terminal, -1.0, True
        elif next_state > self.n_states:
            next_state, reward, self.terminated = self.right_terminal, 1.0, True
        else:
            reward = 0.0

        self.state = next_state
        return next_state, reward, self.terminated


def transition_model(n_states: int = N_STATES, step_range: int = STEP_RANGE
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact one-step transition model of the random walk.

    Args:
        n_states (int, optional): Number of non-terminal states. Defaults to N_STATES.
        step_range (int, optional): Maximum step size in either direction. Defaults to STEP_RANGE.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: A tuple containing the transition probability matrix P, the expected immediate reward r, and the probabilities of terminating on the left and right, p_left and p_right.
    """
    _check_sizes(n_states, step_range)
    p = 1.0 / (2 * step_range)  # probability of each possible jump
    idx = np.arange(n_states)  # index i is state i + 1

    P = np.zeros((n_states, n_states))
    p_left = np.zeros(n_states)
    p_right = np.zeros(n_states)

    for k in range(1, step_range + 1):
        right = idx + k
        inside = right < n_states
        P[idx[inside], right[inside]] += p
        p_right[~inside] += p

        left = idx - k
        inside = left >= 0
        P[idx[inside], left[inside]] += p
        p_left[~inside] += p

    r = p_right - p_left
    return P, r, p_left, p_right


def true_values(n_states: int = N_STATES, step_range: int = STEP_RANGE, gamma: float = GAMMA, tol: float = 1e-10,
                max_iters: int = 500_000) -> np.ndarray:
    """Compute the true state values for the random walk using iterative policy evaluation.

    Args:
        n_states (int, optional): Number of non-terminal states. Defaults to N_STATES.
        step_range (int, optional): Maximum step size in either direction. Defaults to STEP_RANGE.
        gamma (float, optional): Discount factor. Defaults to GAMMA.
        tol (float, optional): Convergence tolerance. Defaults to 1e-10.
        max_iters (int, optional): Maximum number of iterations. Defaults to 500_000.

    Raises:
        RuntimeError: If the iterative policy evaluation does not converge within the maximum number of iterations.

    Returns:
        np.ndarray: True state values including terminal states.
    """
    P, r, _, _ = transition_model(n_states, step_range)
    v = np.zeros(n_states)
    for _ in range(max_iters):
        v_new = r + gamma * (P @ v)
        delta = np.max(np.abs(v_new - v))
        v = v_new
        if delta < tol:
            break
    else:
        raise RuntimeError(
            f"Policy evaluation did not converge in {max_iters} sweeps (last change {delta:.3g})."
        )

    values = np.zeros(n_states + 2)
    values[1:-1] = v
    return values


def state_distribution(n_states: int = N_STATES, step_range: int = STEP_RANGE,
                       start_state: int | None = None) -> np.ndarray:
    """On-policy state distribution mu: the fraction of time spent in each state (Sutton & Barto, eqs. 9.2-9.3).

    The expected number of visits per episode satisfies eta = h + P^T eta, where h puts all of the
    start probability on the start state. It is solved exactly and normalised: mu = eta / sum(eta).

    Args:
        n_states (int, optional): Number of non-terminal states. Defaults to N_STATES.
        step_range (int, optional): Maximum step size in either direction. Defaults to STEP_RANGE.
        start_state (int | None, optional): State every episode starts in. Defaults to n_states // 2.

    Raises:
        ValueError: If start_state is out of range.

    Returns:
        np.ndarray: mu indexed by state number (length n_states + 2), with 0 for both terminal states.
    """
    if start_state is None:
        start_state = n_states // 2 if n_states > 1 else 1
    if not 1 <= start_state <= n_states:
        raise ValueError(f"start_state must be in 1..{n_states}, got {start_state}")

    P, _, _, _ = transition_model(n_states, step_range)
    h = np.zeros(n_states)
    h[start_state - 1] = 1.0
    eta = np.linalg.solve(np.eye(n_states) - P.T, h)

    mu = np.zeros(n_states + 2)
    mu[1:-1] = eta / eta.sum()
    return mu
