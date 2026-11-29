"""Test-only helpers."""

import numpy as np

from features import TabulatedFeatureMap


def one_hot(n_states: int, n_groups: int | None = None) -> TabulatedFeatureMap:
    """One-hot features over ``n_groups`` contiguous groups of states (tabular when n_groups = n_states).

    State s is in group (s - 1) * n_groups // n_states. Their updates are exact and easy to check
    by hand, which makes them the features of choice for testing the agents.
    """
    n_groups = n_states if n_groups is None else n_groups
    return TabulatedFeatureMap(n_states, np.eye(n_groups)[np.arange(n_states) * n_groups // n_states])
