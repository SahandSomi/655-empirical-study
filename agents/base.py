from __future__ import annotations

import numpy as np

from features.base import FeatureMap


class LinearAgent:
    """Shared parts of the linear prediction agents: v_hat(s, w) = w @ x(s), starting from w = 0.

    ``start(state)``, ``step(reward, state)`` for every episode's
    non-terminal transition and ``end(reward)`` for the last one.
    """

    def __init__(self, features: FeatureMap, alpha: float, gamma: float = 1.0) -> None:
        """Initialize the agent with zero weights.

        Args:
            features (FeatureMap): Feature map giving x(s).
            alpha (float): Step size > 0.
            gamma (float, optional): Discount factor in [0, 1]. Defaults to 1.0.

        Raises:
            ValueError: If alpha or gamma is out of range.
        """
        if alpha <= 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        if not 0 <= gamma <= 1:
            raise ValueError(f"gamma must be in [0, 1], got {gamma}")

        self.features = features
        self.alpha = alpha
        self.gamma = gamma
        self.w = np.zeros(features.num_features)
        self._in_episode = False

    def _check_in_episode(self) -> None:
        """Check if an episode is currently in progress.

        Raises:
            RuntimeError: If no episode is currently in progress.
        """
        if not self._in_episode:
            raise RuntimeError("No episode in progress; call start() first.")
