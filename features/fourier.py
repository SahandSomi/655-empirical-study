from __future__ import annotations

import numpy as np

from features.base import TabulatedFeatureMap, unit_interval


class FourierBasis(TabulatedFeatureMap):
    """Fourier cosine basis (Sutton & Barto, Section 9.5.2), one-dimensional case.

    With the state scaled to s_tilde = (s - 1) / (n_states - 1) in [0, 1], the features are

        x_i(s) = cos(i * pi * s_tilde),   i = 0, 1, ..., order

    so there are order + 1 features, and x_0 = 1 is a constant (bias) feature.
    """

    def __init__(self, n_states: int = 1000, order: int = 5) -> None:
        """Initialize the basis.

        Args:
            n_states (int, optional): Number of non-terminal states. Defaults to 1000.
            order (int, optional): Highest frequency. Defaults to 5.

        Raises:
            ValueError: If order is negative.
        """
        if order < 0:
            raise ValueError(f"order must be >= 0, got {order}")
        self.order = order
        s = unit_interval(n_states)
        super().__init__(n_states, np.cos(np.pi * s[:, None] * np.arange(order + 1)))

    @property
    def label(self) -> str:
        return f"Fourier basis (order {self.order})"
