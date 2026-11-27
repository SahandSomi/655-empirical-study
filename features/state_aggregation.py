from __future__ import annotations

import numpy as np

from features.base import FeatureMap


class StateAggregation(FeatureMap):
    """State aggregation (Sutton & Barto, Example 9.1): one-hot features over groups of states.

    The states are split into ``n_groups`` contiguous groups whose sizes differ by at most one.
    State s belongs to group ``(s - 1) * n_groups // n_states``, and x(s) is 1 for that group
    and 0 for every other group. With 1000 states and 10 groups, states 1-100 form group 0,
    101-200 group 1, and so on.
    """

    def __init__(self, n_states: int = 1000, n_groups: int = 10) -> None:
        """Initialize the aggregation.

        Args:
            n_states (int, optional): Number of non-terminal states. Defaults to 1000.
            n_groups (int, optional): Number of groups (features). Defaults to 10.

        Raises:
            ValueError: If n_groups is not in 1..n_states.
        """
        super().__init__(n_states)
        if not 1 <= n_groups <= n_states:
            raise ValueError(f"n_groups must be in 1..{n_states}, got {n_groups}")
        self.n_groups = n_groups

        groups = np.arange(n_states) * n_groups // n_states  # group of state s is groups[s - 1]
        self._table = np.eye(n_groups)[groups]
        self._table.setflags(write=False)  # callers get rows of this table; keep them read-only

    @property
    def num_features(self) -> int:
        return self.n_groups

    def group(self, state: int) -> int:
        """Return the index of the group that contains ``state``."""
        self._check_state(state)
        return (state - 1) * self.n_groups // self.n_states

    def __call__(self, state: int) -> np.ndarray:
        self._check_state(state)
        return self._table[state - 1]

    def matrix(self, states=None) -> np.ndarray:
        if states is None:
            return self._table.copy()
        return super().matrix(states)
