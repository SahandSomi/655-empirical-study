from __future__ import annotations

import numpy as np

from agents.base import LinearAgent


class GradientMC(LinearAgent):
    """Gradient Monte Carlo prediction with linear function approximation.

    The value estimate is v_hat(s, w) = w @ x(s), where x is the feature map. After each episode,
    for t = 0, 1, ..., T-1 in order:

        w <- w + alpha * (G_t - v_hat(S_t, w)) * x(S_t)

    where G_t is the return from time t. Each update uses the weights left by the previous one.

    The agent follows: ``start(state)``, ``step(reward, state)`` for every
    non-terminal transition and ``end(reward)`` for the last one. The task follow fix policy, so
    the agent does not choose actions and these methods return nothing. Learning happens in ``end()``.

    """

    def start(self, state: int) -> None:
        """Begin an episode in the given state.

        Args:
            state (int): The initial state of the episode.
        """
        self._states = [state]
        self._rewards: list[float] = []
        self._in_episode = True

    def step(self, reward: float, state: int) -> None:
        """Record a transition that received ``reward`` and landed in non-terminal ``state``.

        Args:
            reward (float): The reward received for the transition.
            state (int): The non-terminal state reached after the transition.
        """
        self._check_in_episode()
        self._rewards.append(float(reward))
        self._states.append(state)

    def end(self, reward: float) -> None:
        """Record the final reward and update w from the whole episode.

        Args:
            reward (float): The final reward of the episode.
        """
        self._check_in_episode()
        self._rewards.append(float(reward))
        self._learn(self._states, self._rewards)
        self._states, self._rewards = [], []
        self._in_episode = False

    def _learn(self, states: list[int], rewards: list[float]) -> None:
        """
        Update the weight vector w using the states and rewards from an episode according to the Gradient Monte Carlo rule.
        Args:
            states (list[int]): The sequence of states visited in the episode.
            rewards (list[float]): The sequence of rewards received in the episode.
        """
        returns = np.empty(len(rewards))
        g = 0.0
        for t in range(len(rewards) - 1, -1, -1):
            g = rewards[t] + self.gamma * g
            returns[t] = g

        w, alpha, features = self.w, self.alpha, self.features
        for state, g in zip(states, returns):
            x = features(state)
            w += alpha * (g - w @ x) * x
