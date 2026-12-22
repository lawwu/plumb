"""Run refits in parallel without changing what they decide.

Two things make a string of refits slow. Each one asks for every core, which on
a small dataset costs more in thread coordination than it saves. And greedy
elimination looks sequential, because each trial depends on the last verdict.

``RefitPool`` runs a few refits at once in threads, each limited to its share of
the cores. ``greedy_drop`` guesses the verdicts ahead (a feature whose importance
is within the tolerance will probably go) and runs the trials that follow from
those guesses together. Results are read in order, and everything after a wrong
guess is thrown away and rerun, so the outcome is the sequential one.

Threads, not processes: nothing has to be pickled or re-imported, and the heavy
part of a fit releases the GIL.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Self

import sklearn
from sklearn.base import clone
from threadpoolctl import threadpool_limits

from plumb import adapters

MAX_AUTO_JOBS = 4  # each running refit holds its own copy of the training data


class RefitPool:
    """``jobs`` refits at a time, each using at most ``threads`` threads."""

    def __init__(self, jobs: int | None = None):
        cores = os.cpu_count() or 1
        self.jobs = jobs or min(max(cores // 2, 1), MAX_AUTO_JOBS)
        self.threads = max(cores // self.jobs, 1)

    def __enter__(self) -> Self:
        # BLAS limits are process-wide, so set them once here. OpenMP limits belong to
        # the calling thread, so each worker sets its own.
        self._blas = threadpool_limits(self.threads, user_api="blas")
        self._config = sklearn.get_config()
        self._pool = ThreadPoolExecutor(self.jobs, "plumb-refit", initializer=self._start_worker)
        return self

    def __exit__(self, *exc) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._blas.restore_original_limits()

    def _start_worker(self) -> None:
        threadpool_limits(self.threads, user_api="openmp")
        sklearn.set_config(**self._config)  # scikit-learn's config is per thread

    def submit(self, fn: Callable, *args) -> Future:
        return self._pool.submit(fn, *args)

    def fit(self, model, X, y, weight=None):
        """Fit a fresh clone, limited to this pool's thread share."""
        return adapters.fit(adapters.limit_threads(clone(model), self.threads), X, y, weight)


def greedy_drop(ranked: list[tuple[str, float]], score_without: Callable[[list[str]], float],
                full: float, tol: float, max_trials: int, pool: RefitPool,
                ) -> tuple[list[str], list[tuple[str, float, float, bool]]]:
    """Try dropping each candidate in order; keep it dropped if the loss stays within ``tol``.

    ``ranked`` is (feature, importance). Returns the dropped features and one
    (feature, importance, score, dropped) row per trial. ``max_trials`` counts
    trials whose verdict was used; a wrong guess can cost up to ``jobs - 1`` more.
    """
    dropped: list[str] = []
    rows = []
    todo = ranked[:max(max_trials, 0)]
    while todo:
        batch, assumed = [], dropped
        for feature, importance in todo[:pool.jobs]:
            trial = [*assumed, feature]
            guess = importance <= tol
            batch.append((feature, importance, trial, guess, pool.submit(score_without, trial)))
            if guess:
                assumed = trial
        used = 0
        for feature, importance, trial, guess, future in batch:
            score = future.result()
            used += 1
            drop = full - score <= tol
            rows.append((feature, importance, score, drop))
            if drop:
                dropped = trial
            if drop != guess:  # the later trials started from the wrong feature set
                break
        for *_, future in batch[used:]:
            future.cancel()
        todo = todo[used:]
    return dropped, rows
