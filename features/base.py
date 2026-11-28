from __future__ import annotations

import itertools
from abc import ABC, abstractmethod
from collections.abc import Iterable

import numpy as np


class FeatureMap(ABC):
    """Maps a non-terminal state s in 1..n_states to a feature vector x(s).

    Linear agents use v_hat(s, w) = w @ x(s), so the gradient of v_hat with respect to w is
    x(s). Terminal states have no features: their value is 0 by definition.

    Implementations: StateAggregation, PolynomialBasis and FourierBasis (Sutton & Barto,
    Section 9.5). The last two scale the state to [0, 1], or take [0, 1]^k coordinates for a
    multi-dimensional state such as a maze cell.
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

    @property
    def label(self) -> str:
        """Short description for plots and logs."""
        return type(self).__name__

    def _check_state(self, state: int) -> None:
        if not 1 <= state <= self.n_states:
            raise ValueError(f"state must be in 1..{self.n_states}, got {state}")


class TabulatedFeatureMap(FeatureMap):
    """A feature map computed once for every state and stored as a read-only table.

    The random walk has few enough states that every x(s) fits in memory, which makes x(s) a
    row lookup during learning. Row s - 1 of the table is x(s).
    """

    def __init__(self, n_states: int, table: np.ndarray) -> None:
        super().__init__(n_states)
        table = np.array(table, dtype=float)
        if table.ndim != 2 or table.shape[0] != n_states:
            raise ValueError(f"table must have shape ({n_states}, d), got {table.shape}")
        table.setflags(write=False)  # callers get rows of this table; keep them read-only
        self._table = table

    @property
    def num_features(self) -> int:
        return self._table.shape[1]

    def __call__(self, state: int) -> np.ndarray:
        self._check_state(state)
        return self._table[state - 1]

    def matrix(self, states: Iterable[int] | None = None) -> np.ndarray:
        if states is None:
            return self._table.copy()
        return super().matrix(states)


def unit_interval(n_states: int) -> np.ndarray:
    """States 1..n_states scaled to [0, 1]: s_tilde = (s - 1) / (n_states - 1). A single state maps to 0."""
    if n_states == 1:
        return np.zeros(1)
    return np.arange(n_states) / (n_states - 1)


def state_coordinates(n_states: int, coords: np.ndarray | None) -> np.ndarray:
    """Coordinates of states 1..n_states as an (n_states, k) array in [0, 1].

    ``coords=None`` means a one-dimensional state, s_tilde = unit_interval(n_states). A
    multi-dimensional task such as the maze passes its own (n_states, k) coordinates.
    """
    if coords is None:
        return unit_interval(n_states)[:, None]
    coords = np.array(coords, dtype=float)
    if coords.ndim == 1:
        coords = coords[:, None]
    if coords.ndim != 2 or coords.shape[0] != n_states:
        raise ValueError(f"coords must have shape ({n_states}, k), got {coords.shape}")
    if coords.min() < 0 or coords.max() > 1:
        raise ValueError("coords must lie in [0, 1]")
    return coords


def exponents(order: int, k: int) -> np.ndarray:
    """Every integer vector c in {0, ..., order}^k, shape ((order + 1)^k, k), in lexicographic order.

    These index the multi-dimensional polynomial and Fourier features (Sutton & Barto, Section 9.5).
    For k = 1 the rows are 0, 1, ..., order.
    """
    if order < 0:
        raise ValueError(f"order must be >= 0, got {order}")
    return np.array(list(itertools.product(range(order + 1), repeat=k)), dtype=float).reshape(-1, k)
