"""Parallel refits must reach exactly the verdicts that refitting in turn would."""

from __future__ import annotations

import random

import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plumb import adapters, config
from plumb.refits import RefitPool, greedy_drop

TOL = 0.05


def _in_turn(ranked, score_without, full, tol, max_trials):
    dropped, rows = [], []
    for feature, importance in ranked[:max_trials]:
        score = score_without([*dropped, feature])
        drop = full - score <= tol
        rows.append((feature, importance, score, drop))
        if drop:
            dropped = [*dropped, feature]
    return dropped, rows


@pytest.mark.parametrize("jobs", [1, 2, 4])
def test_parallel_drops_match_in_turn_drops(jobs):
    with RefitPool(jobs) as pool:
        for seed in range(150):
            rng = random.Random(seed)
            names = [f"f{i}" for i in range(rng.randint(0, 9))]
            # Importance is only loosely tied to the score, so many guesses are wrong, and
            # the score depends on the whole set, so a stale trial would change the answer.
            ranked = sorted(((n, rng.uniform(0, 0.12)) for n in names), key=lambda t: t[1])

            def score(cols, seed=seed):
                return 0.9 - random.Random(f"{seed}{sorted(cols)}").uniform(0, 0.1)

            limit = rng.randint(0, 10)
            assert greedy_drop(ranked, score, 0.9, TOL, limit, pool) == \
                _in_turn(ranked, score, 0.9, TOL, limit)


def test_a_discarded_trial_cannot_fail_the_run():
    def score(cols):
        if "a" in cols and "b" in cols:  # only reachable by wrongly guessing "a" drops
            raise RuntimeError("never asked for in turn")
        return 0.5 if "a" in cols else 0.9

    with RefitPool(4) as pool:
        dropped, rows = greedy_drop([("a", 0.0), ("b", 0.0)], score, 0.9, TOL, 10, pool)
    assert dropped == ["b"]
    assert [r[3] for r in rows] == [False, True]


def test_a_real_trial_failure_is_raised():
    def score(cols):
        raise RuntimeError("fit failed")

    with RefitPool(2) as pool, pytest.raises(RuntimeError, match="fit failed"):
        greedy_drop([("a", 0.0)], score, 0.9, TOL, 10, pool)


def test_limit_threads_caps_but_never_raises_the_users_choice():
    def n_jobs(value):
        pipe = make_pipeline(StandardScaler(), RandomForestClassifier(n_jobs=value))
        return adapters.limit_threads(pipe, 2)[-1].n_jobs

    assert [n_jobs(v) for v in (-1, 8, 1, None)] == [2, 2, 1, None]


def test_limit_threads_reaches_boosting_libraries():
    xgb, lgb = pytest.importorskip("xgboost"), pytest.importorskip("lightgbm")
    assert adapters.limit_threads(xgb.XGBClassifier(), 2).n_jobs == 2
    assert adapters.limit_threads(lgb.LGBMClassifier(n_jobs=1), 2).n_jobs == 1
    params = {"objective": "binary", "n_jobs": 8}
    est = adapters.limit_threads(adapters.BoosterClassifier("lightgbm", params), 2)
    assert est.params == {"objective": "binary", "num_threads": 2}
    assert params == {"objective": "binary", "n_jobs": 8}  # the caller's dict is untouched


@pytest.mark.parametrize("value", ["0", "-1", "2.5", "true", '"4"'])
def test_bad_refit_jobs_is_rejected(tmp_path, value):
    (tmp_path / "plumb.toml").write_text(f'[model]\npath = "m"\nrefit_jobs = {value}\n')
    with pytest.raises(ValueError, match="refit_jobs"):
        config.load(tmp_path)
