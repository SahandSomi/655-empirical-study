from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable

import numpy as np


class FeatureMap(ABC):
    """Maps a non-terminal state s in 1..n_states to a feature vector x(s).

    Linear agents use v_hat(s, w) = w @ x(s), so the gradient of v_hat with respect to w is
    x(s). Terminal states have no features: their value is 0 by definition.

    State aggregation is the only implementation for now. PolynomialBasis and FourierBasis
    (Sutton & Barto, Section 9.5) will subclass this next; they will scale the state to [0, 1]
    themselves.
    """

    def __init__(self, n_states: int) -> None:
        """Initialize the feature map.

        Args:
            n_states (int): Number of non-terminal states.

        Raises:
            ValueError: If n_states is less than 1.
        """
        if n_states < 1:
            raise ValueError(f"n_states must be >= 1, got {n_states}")
        self.n_states = n_states

    @property
    @abstractmethod
    def num_features(self) -> int:
        """Length d of every feature vector."""

    @abstractmethod
    def __call__(self, state: int) -> np.ndarray:
        """Return the feature vector x(state), of shape (num_features,)."""

    def matrix(self, states: Iterable[int] | None = None) -> np.ndarray:
        """Stack feature vectors as rows.

        Args:
            states (Iterable[int] | None, optional): States to include. Defaults to all states 1..n_states.

        Returns:
            np.ndarray: Array of shape (len(states), num_features); row i is x(states[i]).
        """
        if states is None:
            states = range(1, self.n_states + 1)
        return np.array([self(s) for s in states], dtype=float).reshape(-1, self.num_features)

    def _check_state(self, state: int) -> None:
        if not 1 <= state <= self.n_states:
            raise ValueError(f"state must be in 1..{self.n_states}, got {state}")
