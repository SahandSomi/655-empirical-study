"""One learning run per call: the unit every experiment repeats over configurations and seeds.

A run builds a fresh agent and a freshly seeded environment, trains for a number of episodes and
records sqrt(VE) after each one. The environment's seed is the only source of randomness (the
agents are deterministic), so a run depends only on its arguments: the same (config, seed) gives
bit-identical results in any process, in any order, next to any other runs.

- Random walk: ``WalkConfig`` + ``run_random_walk`` (gradient MC; ``run_gradient_mc`` returns more detail)
- Dyna Maze:   ``MazeConfig`` + ``run_maze`` (gradient MC or semi-gradient TD(0), 2D bases)

``run_random_walk`` and ``run_maze`` share the signature ``run(config, episodes, seed, v_true, mu)``
that ``experiments.parallel.sweep`` expects.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from agents import GradientMC, SemiGradientTD0, run_episode
from env import maze, random_walk
from experiments.metrics import rms_value_error
from features import FeatureMap, make_features

BASIS_NAMES = {"polynomial": "Polynomial", "fourier": "Fourier"}
METHODS = {"mc": ("Gradient MC", GradientMC), "td": ("Semi-gradient TD(0)", SemiGradientTD0)}


def walk_truth() -> tuple[np.ndarray, np.ndarray]:
    """True values and on-policy distribution of the 1000-state random walk."""
    return random_walk.true_values(), random_walk.state_distribution()


def maze_truth() -> tuple[np.ndarray, np.ndarray]:
    """True values and on-policy distribution of the Dyna Maze under the random policy."""
    return maze.true_values(), maze.state_distribution()


def basis_label(basis: str, order: int) -> str:
    return f"{BASIS_NAMES[basis]}, order {order}"


def line_label(method: str, basis: str) -> str:
    return f"{METHODS[method][0]}, {BASIS_NAMES[basis]}"


def feature_params(name: str, groups: int = 10, order: int = 5) -> dict:
    """Constructor arguments for the feature map ``name`` from command-line options."""
    return {"n_groups": groups} if name == "aggregation" else {"order": order}


# Feature maps this process has built, by key. Building a high-order basis costs more than a short
# run, so each worker process builds each one once and reuses it (feature maps are read-only).
_feature_cache: dict = {}


def cached_features(key, build: Callable[[], FeatureMap]) -> FeatureMap:
    """The feature map for ``key``, built with ``build()`` the first time this process needs it."""
    if key not in _feature_cache:
        _feature_cache[key] = build()
    return _feature_cache[key]


# --- random walk: gradient MC ----------------------------------------------------------


@dataclass
class WalkConfig:
    """One random-walk setup: a feature map (by name and constructor arguments) and a step size."""

    features: str  # a key of features.FEATURES
    params: dict = field(default_factory=dict)  # e.g. {"n_groups": 10} or {"order": 5}
    alpha: float = 1e-4

    def make_features(self) -> FeatureMap:
        return make_features(self.features, random_walk.N_STATES, **self.params)


@dataclass
class RunResult:
    """Outcome of one run of gradient MC."""

    alpha: float
    seed: int
    errors: np.ndarray  # shape (episodes,): sqrt(VE) after each episode
    lengths: np.ndarray  # shape (episodes,): steps in each episode
    w: np.ndarray  # final weights


def run_gradient_mc(
    features: FeatureMap,
    alpha: float,
    episodes: int,
    seed: int,
    v_true: np.ndarray,
    mu: np.ndarray,
    n_states: int = random_walk.N_STATES,
    step_range: int = random_walk.STEP_RANGE,
    progress: Callable[[int, float], None] | None = None,
) -> RunResult:
    """Train a fresh gradient MC agent for ``episodes`` episodes on a freshly seeded random walk.

    Args:
        features (FeatureMap): Feature map; it is only read, so one instance can serve many runs.
        alpha (float): Step size.
        episodes (int): Number of episodes.
        seed (int): Seed for the environment. The agent itself has no randomness.
        v_true (np.ndarray): True values indexed by state number, from ``true_values``.
        mu (np.ndarray): State distribution indexed by state number, from ``state_distribution``.
        n_states (int, optional): Number of non-terminal states. Defaults to N_STATES.
        step_range (int, optional): Maximum jump in either direction. Defaults to STEP_RANGE.
        progress (Callable[[int, float], None] | None, optional): Called as progress(episode, error)
            after every tenth of the run. Defaults to None.

    Returns:
        RunResult: Per-episode sqrt(VE) and episode lengths, and the final weights.
    """
    if features.n_states != n_states:
        raise ValueError(f"features cover {features.n_states} states, the walk has {n_states}")

    env = random_walk.RandomWalk(n_states=n_states, step_range=step_range, seed=seed)
    agent = GradientMC(features, alpha, gamma=random_walk.GAMMA)

    X = features.matrix()
    v_true_s, mu_s = v_true[1:-1], mu[1:-1]
    report_every = max(1, episodes // 10)

    errors = np.empty(episodes)
    lengths = np.empty(episodes, dtype=int)
    for episode in range(episodes):
        lengths[episode] = run_episode(env, agent)
        errors[episode] = rms_value_error(X @ agent.w, v_true_s, mu_s)
        if progress is not None and (episode + 1) % report_every == 0:
            progress(episode + 1, errors[episode])

    return RunResult(alpha=alpha, seed=seed, errors=errors, lengths=lengths, w=agent.w.copy())


def run_random_walk(config: WalkConfig, episodes: int, seed: int, v_true: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """One gradient MC run on the random walk; returns sqrt(VE) after every episode."""
    features = cached_features((config.features, tuple(sorted(config.params.items()))), config.make_features)
    return run_gradient_mc(features, config.alpha, episodes, seed, v_true, mu).errors


# --- Dyna Maze: gradient MC and semi-gradient TD(0) ------------------------------------


@dataclass(frozen=True)
class MazeConfig:
    """One maze setup: a method ("mc" or "td"), a basis and order, and a normalized step size."""

    method: str
    basis: str
    order: int
    alpha: float


def feature_norm(features: FeatureMap, mu: np.ndarray) -> float:
    """E_mu[x^T x]: mean squared length of the feature vector under mu (indexed by state number)."""
    X = features.matrix()
    return float(mu[1:] @ (X * X).sum(axis=1))


def run_maze(config: MazeConfig, episodes: int, seed: int, v_true: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """Train a fresh agent for ``episodes`` episodes on a freshly seeded maze; return sqrt(VE) per episode.

    ``config.alpha`` is a normalized step size: the agent uses alpha / E_mu[x^T x] (Sutton & Barto,
    Eq. 9.19). A 2D basis of order n has (n + 1)^2 features, so ||x||^2 grows quickly with the
    order (Fourier: about 21, 69 and 246 for orders 5, 10 and 20); normalizing lets one alpha per
    method and basis suit every order.

    ``v_true`` and ``mu`` are indexed by state number (length N_STATES + 1, goal at index 0).
    """
    features = cached_features(
        ("maze", config.basis, config.order),
        lambda: make_features(config.basis, maze.N_STATES, order=config.order, coords=maze.coordinates()),
    )
    agent = METHODS[config.method][1](features, config.alpha / feature_norm(features, mu), gamma=maze.GAMMA)
    env = maze.Maze(seed=seed)
    X, v_true_s, mu_s = features.matrix(), v_true[1:], mu[1:]
    errors = np.empty(episodes)
    with np.errstate(over="ignore", invalid="ignore"):  # a too-large step size diverges to inf/nan; that's a result
        for episode in range(episodes):
            run_episode(env, agent)
            errors[episode] = rms_value_error(X @ agent.w, v_true_s, mu_s)
    return errors
