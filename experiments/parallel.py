"""Run many (configuration, seed) pairs on a pool of worker processes.

A pool of ``workers`` processes takes (configuration, seed) tasks from the pool's queue; each task
is one call of ``run(config, episodes, seed, v_true, mu)`` (see ``experiments.runs``). Processes,
not threads: the runs are pure-Python CPU work, which threads can't run in parallel.

Each run's result depends only on its own (config, seed), so the output is the same whatever the
number of workers or the order in which tasks finish (tests/test_reproducibility.py checks this).
"""

from __future__ import annotations

import multiprocessing as mp
import os
from collections.abc import Callable

import numpy as np

RunFn = Callable[[object, int, int, np.ndarray, np.ndarray], np.ndarray]


def default_workers() -> int:
    """CPU count - 2 (at least 1): leaves the machine responsive during long sweeps."""
    return max(1, (os.cpu_count() or 1) - 2)


# --- worker side --------------------------------------------------------------------

_shared: dict = {}  # filled once in every worker process by _init_worker


def _init_worker(run: RunFn, v_true: np.ndarray, mu: np.ndarray, episodes: int, summarize) -> None:
    """Give a worker the inputs that every task shares, so they aren't sent with each task."""
    _shared.update(run=run, v_true=v_true, mu=mu, episodes=episodes, summarize=summarize)


def _run_one(task: tuple[int, int, object, int]) -> tuple[int, int, np.ndarray]:
    """One run. ``task`` is (config index, seed index, config, seed); returns the indices and sqrt(VE)
    per episode, or ``summarize(errors)`` if a summary function was given."""
    i, j, config, seed = task
    errors = _shared["run"](config, _shared["episodes"], seed, _shared["v_true"], _shared["mu"])
    summarize = _shared["summarize"]
    return i, j, errors if summarize is None else np.asarray(summarize(errors))


# --- parent side --------------------------------------------------------------------


def sweep(configs: list, seeds: list[int], episodes: int, workers: int, run: RunFn,
          v_true: np.ndarray, mu: np.ndarray, summarize: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
    """Run every (config, seed) pair on a pool of ``workers`` processes.

    Args:
        configs: Configurations, each passed to ``run`` as is (must be picklable).
        seeds: Environment seeds; every configuration is run with every seed.
        episodes: Episodes per run.
        workers: Number of worker processes.
        run: Top-level function ``run(config, episodes, seed, v_true, mu) -> errors``, e.g.
            ``experiments.runs.run_random_walk`` or ``run_maze``.
        v_true, mu: True values and state distribution passed to ``run``.
        summarize: Optional top-level function applied in the worker to each run's sqrt(VE) curve;
            only its result is sent back and stored. Use it to keep memory small when there are
            many runs. Defaults to None (keep the whole curve).

    Returns:
        np.ndarray: errors[i, j, e] = sqrt(VE) after episode e of the run with configs[i] and seeds[j];
            with ``summarize``, errors[i, j] = summarize(that run's curve).
    """
    tasks = [(i, j, config, seed) for i, config in enumerate(configs) for j, seed in enumerate(seeds)]
    result_shape = (episodes,) if summarize is None else np.shape(summarize(np.zeros(episodes)))
    errors = np.empty((len(configs), len(seeds), *result_shape))

    with mp.Pool(workers, initializer=_init_worker, initargs=(run, v_true, mu, episodes, summarize)) as pool:
        for done, (i, j, run_errors) in enumerate(pool.imap_unordered(_run_one, tasks), start=1):
            errors[i, j] = run_errors
            if done % max(1, len(tasks) // 100) == 0 or done == len(tasks):  # at most ~100 progress lines
                print(f"  {done:>4}/{len(tasks)}  {configs[i]}  seed={seeds[j]}", flush=True)
    return errors
