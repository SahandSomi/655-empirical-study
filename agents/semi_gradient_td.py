from __future__ import annotations

from agents.base import LinearAgent


class SemiGradientTD0(LinearAgent):
    """Semi-gradient TD(0) prediction with linear function approximation.

    The value estimate is v_hat(s, w) = w @ x(s). After every transition S -> S' with reward R:

        w <- w + alpha * (R + gamma * v_hat(S', w) - v_hat(S, w)) * x(S)

    and v_hat(terminal) = 0. Unlike gradient MC, it learns during the episode. The target
    R + gamma * v_hat(S', w) depends on w.

    Same interface as GradientMC: ``start(state)``, ``step(reward, state)`` for every
    non-terminal transition and ``end(reward)`` for the last one.
    """

    def start(self, state: int) -> None:
        """Begin an episode in the given state.

        Args:
            state (int): The initial state of the episode.
        """
        self._state = state
        self._x = self.features(state)
        self._in_episode = True

    def step(self, reward: float, state: int) -> None:
        """Update from a transition that received ``reward`` and landed in non-terminal ``state``.

        Args:
            reward (float): The reward received for the transition.
            state (int): The non-terminal state reached after the transition.
        """
        self._check_in_episode()
        x_next = self.features(state)
        w = self.w
        w += self.alpha * (reward + self.gamma * (w @ x_next) - w @ self._x) * self._x
        self._state, self._x = state, x_next

    def end(self, reward: float) -> None:
        """Update from the final transition (its next state is terminal, value 0) and close the episode.

        Args:
            reward (float): The final reward of the episode.
        """
        self._check_in_episode()
        w = self.w
        w += self.alpha * (reward - w @ self._x) * self._x
        self._in_episode = False
