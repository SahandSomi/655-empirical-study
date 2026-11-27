from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from features.base import FeatureMap


class GradientMC:
    """Gradient Monte Carlo prediction with linear function approximation (Sutton & Barto, Section 9.3).

    The value estimate is v_hat(s, w) = w @ x(s), where x is the feature map. After each episode,
    for t = 0, 1, ..., T-1 in order:

        w <- w + alpha * (G_t - v_hat(S_t, w)) * x(S_t)

    where G_t is the return from time t. Each update uses the weights left by the previous one.

    The agent follows the RL-Glue pattern: ``start(state)``, ``step(reward, state)`` for every
    non-terminal transition and ``end(reward)`` for the last one. The task has no actions, so
    these methods return nothing. Learning happens in ``end()``.
    """

    def __init__(self, features: FeatureMap, alpha: float, gamma: float = 1.0) -> None:
        """Initialize the agent with zero weights.

        Args:
            features (FeatureMap): Feature map giving x(s).
            alpha (float): Step size > 0.
            gamma (float, optional): Discount factor in [0, 1]. Defaults to 1.0.

        Raises:
            ValueError: If alpha or gamma is out of range.
        """
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        if not 0 <= gamma <= 1:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")
        self.features = features
        self.alpha = alpha
        self.gamma = gamma
        self.w = np.zeros(features.num_features)

        self._states: list[int] | None = None 
        self._rewards: list[float] = []

    def value(self, state: int) -> float:
        """Return v_hat(state, w)."""
        return float(self.w @ self.features(state))

    def values(self, states: Iterable[int] | None = None) -> np.ndarray:
        """Return v_hat for several states (default: all states 1..n_states)."""
        return self.features.matrix(states) @ self.w

    def start(self, state: int) -> None:
        """Begin an episode in ``state``."""
        self._states = [state]
        self._rewards = []

    def step(self, reward: float, state: int) -> None:
        """Record a transition that received ``reward`` and landed in non-terminal ``state``."""
        self._check_in_episode()
        self._rewards.append(float(reward))
        self._states.append(state)

    def end(self, reward: float) -> None:
        """Record the final reward and update w from the whole episode."""
        self._check_in_episode()
        self._rewards.append(float(reward))
        self._learn(self._states, self._rewards)
        self._states = None
        self._rewards = []

    def _learn(self, states: list[int], rewards: list[float]) -> None:
        # rewards[t] is R_{t+1}, so G_t = rewards[t] + gamma * G_{t+1}.
        returns = np.empty(len(rewards))
        g = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            g = rewards[t] + self.gamma * g
            returns[t] = g

        w, alpha, features = self.w, self.alpha, self.features
        for state, g in zip(states, returns):
            x = features(state)
            w += alpha * (g - w @ x) * x

    def _check_in_episode(self) -> None:
        if self._states is None:
            raise RuntimeError("No episode in progress; call start() first.")
