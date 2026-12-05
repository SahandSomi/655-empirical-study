"""Error measure and per-run summaries shared by the experiments."""

from __future__ import annotations

import numpy as np

# Per-run summaries of a sqrt(VE) curve, as computed by auc_and_final, with their axis labels.
METRICS = {
    "auc": "AUC: mean $\\sqrt{\\overline{VE}}$ over all episodes",
    "final": "Mean $\\sqrt{\\overline{VE}}$ over the last 10% of episodes",
}


# Step-size plots draw only the mean over all episodes; "final" is saved in results.npz but not plotted.
PLOTTED_METRICS = ("auc",)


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


def initial_error(v_true: np.ndarray, mu: np.ndarray) -> float:
    """sqrt(VE) of the all-zero estimate, where every agent starts (w = 0)."""
    return rms_value_error(np.zeros_like(v_true), v_true, mu)


def auc_and_final(errors: np.ndarray) -> np.ndarray:
    """Summary of one run's sqrt(VE) curve: [mean over all episodes, mean over the last 10%]."""
    tail = max(1, len(errors) // 10)
    return np.array([errors.mean(), errors[-tail:].mean()])


def split_summary(summary: np.ndarray, n_lines: int, n_alphas: int) -> dict[str, np.ndarray]:
    """Turn sweep output ``summary[config, seed, metric]`` (configs ordered (line, alpha)) into
    ``{"auc": values[line, alpha, seed], "final": ...}``."""
    summary = summary.reshape(n_lines, n_alphas, summary.shape[1], len(METRICS))
    return {metric: summary[..., k] for k, metric in enumerate(METRICS)}


def best_step_sizes(results: dict[str, np.ndarray], alphas: np.ndarray) -> list[tuple[float, float, float, float]]:
    """For each line: (best alpha by auc, its mean auc, best alpha by final, its mean final), means over seeds."""
    rows = []
    for k in range(len(results["auc"])):
        auc, final = results["auc"][k].mean(axis=1), results["final"][k].mean(axis=1)
        a, f = np.nanargmin(auc), np.nanargmin(final)
        rows.append((float(alphas[a]), float(auc[a]), float(alphas[f]), float(final[f])))
    return rows


def log_grid(alpha_min: float, alpha_max: float, per_decade: int) -> np.ndarray:
    """Step sizes from alpha_min to alpha_max (both included), evenly spaced on a log scale."""
    if not 0 < alpha_min < alpha_max:
        raise ValueError(f"need 0 < alpha_min < alpha_max, got {alpha_min}, {alpha_max}")
    n = int(round(np.log10(alpha_max / alpha_min) * per_decade)) + 1
    return np.logspace(np.log10(alpha_min), np.log10(alpha_max), n)


def per_decade(alphas: np.ndarray) -> int:
    """Grid points per factor of 10 of a ``log_grid``."""
    return round((len(alphas) - 1) / np.log10(alphas[-1] / alphas[0]))
