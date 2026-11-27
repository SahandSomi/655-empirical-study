from __future__ import annotations

import numpy as np


def rms_value_error(v_hat: np.ndarray, v_true: np.ndarray, mu: np.ndarray) -> float:
    """Root of the mean squared value error, sqrt(VE).

    VE = sum over s of mu(s) * (v_true(s) - v_hat(s))^2.

    The three arrays must list the same states in the same order: either all indexed by state
    number including terminals (as returned by ``true_values`` and ``state_distribution``), or
    all restricted to the non-terminal states. Terminal states have mu = 0, so they never
    contribute.

    Args:
        v_hat (np.ndarray): Estimated values.
        v_true (np.ndarray): True values v_pi.
        mu (np.ndarray): State distribution (non-negative, sums to 1).

    Raises:
        ValueError: If the arrays have different shapes.

    Returns:
        float: sqrt(VE).
    """
    v_hat, v_true, mu = np.asarray(v_hat), np.asarray(v_true), np.asarray(mu)
    if not v_hat.shape == v_true.shape == mu.shape:
        raise ValueError(f"shapes differ: v_hat {v_hat.shape}, v_true {v_true.shape}, mu {mu.shape}")
    return float(np.sqrt(mu @ (v_true - v_hat) ** 2))
