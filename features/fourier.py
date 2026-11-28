from __future__ import annotations

import numpy as np

from features.base import TabulatedFeatureMap, exponents, state_coordinates


class FourierBasis(TabulatedFeatureMap):
    """Fourier cosine basis (Sutton & Barto, Section 9.5.2).

    With the state scaled to s in [0, 1]^k, there is one feature for every integer vector
    c in {0, ..., order}^k:

        x_c(s) = cos(pi * c . s)

    so there are (order + 1)^k features, and c = 0 gives a constant (bias) feature.

    One-dimensional case (the random walk, the default): s_tilde = (s - 1) / (n_states - 1) and
    x_i(s) = cos(i * pi * s_tilde), i = 0, ..., order. A multi-dimensional task passes ``coords``.
    """

    def __init__(self, n_states: int = 1000, order: int = 5, coords: np.ndarray | None = None) -> None:
        """Initialize the basis.

        Args:
            n_states (int, optional): Number of non-terminal states. Defaults to 1000.
            order (int, optional): Highest frequency in each dimension. Defaults to 5.
            coords (np.ndarray | None, optional): (n_states, k) coordinates in [0, 1] of states
                1..n_states. Defaults to None (one dimension, the scaled state number).

        Raises:
            ValueError: If order is negative or coords has the wrong shape or range.
        """
        if order < 0:
            raise ValueError(f"order must be >= 0, got {order}")
        self.order = order
        s = state_coordinates(n_states, coords)
        self.dims = s.shape[1]
        super().__init__(n_states, np.cos(np.pi * s @ exponents(order, self.dims).T))

    @property
    def label(self) -> str:
        return f"Fourier basis (order {self.order})"
