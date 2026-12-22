"""Score one version of a project's model. Runs in its own process, one per experiment.

    python -m plumb.research_worker request.json result.json

This is the part of the loop an experiment must not be able to change
(autoresearch's ``prepare.py``): it lives in plumb, not in the project. The
project supplies one function that returns an unfitted model. plumb owns the
data, the folds and the metric, so preprocessing inside the model is fitted on
the training part of each fold only.

Results go to a file because experiments print whatever they like.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit

from plumb import adapters
from plumb.config import load
from plumb.gatherers.data import infer_task, read_table, weights_of
from plumb.gatherers.model import _choose_metric, _part, _predictions
from plumb.refits import RefitPool

BOOTSTRAPS = 200
SEED = 0


def load_builder(code_root: Path, spec: str):
    """Import ``path/to/file.py:function`` from ``code_root``."""
    file, _, name = spec.rpartition(":")
    path = code_root / file
    sys.path[:0] = [str(path.parent), str(code_root / "src"), str(code_root)]
    module_spec = importlib.util.spec_from_file_location("plumb_research_target", path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"can't import {file}")
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return getattr(module, name)


def feature_columns(columns: list[str], data) -> list[str]:
    if data.features:
        return data.features
    return [c for c in columns if c not in data.not_features]


def folds(n_folds: int, task: str, y, times) -> list[tuple[np.ndarray, np.ndarray]]:
    """Validation folds inside train.

    With a time column, each fold trains on everything before its block, and the
    blocks cover the latest half of train. Otherwise, seeded shuffled folds.
    """
    if times is not None:
        order = np.argsort(times.to_numpy(), kind="stable")
        size = max(len(order) // (2 * n_folds), 1)
        splits = TimeSeriesSplit(n_folds, test_size=size).split(order)
        return [(order[a], order[b]) for a, b in splits]
    kind = StratifiedKFold if task == "classification" else KFold
    return list(kind(n_folds, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def prediction_probe(model, X, y) -> float:
    """One number that changes if any prediction does.

    Two different models can tie on a score, accuracy above all, so repeated
    training is compared on this instead: the predictions times fixed random weights.
    """
    p = _predictions(model, X)
    if p.dtype.kind not in "fiub":  # class names: use their position
        p = np.searchsorted(np.unique(y.astype(str)), p.astype(str))
    weights = np.random.default_rng(SEED).normal(size=p.size)
    return float(np.dot(p.ravel().astype(float), weights))


def evaluate(request: dict) -> dict:
    t0 = time.perf_counter()
    settings = load(Path(request["root"]))
    data, rc = settings.data, settings.research
    assert data.train and data.test and rc.build  # plumb.research checked them
    train = read_table(data.train)
    features = feature_columns(list(train.columns), data)
    X, y = train[features], train[data.label]
    w = weights_of(train[data.weight], "train") if data.weight else None
    task = infer_task(y)

    build = load_builder(Path(request["code_root"]), rc.build)
    first = adapters.adapt(build(), X)
    metric = _choose_metric(request.get("metric") or settings.model.metric, task, first, y)
    out: dict[str, Any] = {"metric": metric.name, "sign": metric.sign}

    if request["mode"] == "test":
        test = read_table(data.test)
        with RefitPool(1) as pool:
            model = pool.fit(first, X, y, w)
        Xt, yt = test[features], test[data.label]
        wt = weights_of(test[data.weight], "test") if data.weight in test else None
        out["score"] = metric.score(model, Xt, yt, wt)
        # The same rows every time, so two versions' draws can be subtracted pairwise.
        rng = np.random.default_rng(SEED)
        draws = []
        for _ in range(BOOTSTRAPS):
            i = rng.integers(0, len(yt), len(yt))
            one_class = task == "classification" and yt.iloc[i].nunique() < 2
            draws.append(None if one_class else
                         metric.score(model, Xt.iloc[i], yt.iloc[i], _part(wt, i)))
        out["draws"] = draws
    else:
        times = train[data.time_column] if data.time_column else None
        splits = folds(rc.folds, task, y, times)
        if request["mode"] == "last-fold":
            splits = splits[-1:]
        with RefitPool(settings.model.refit_jobs) as pool:
            def score(fit, val):
                model = pool.fit(first, X.iloc[fit], y.iloc[fit], _part(w, fit))
                Xv, yv = X.iloc[val], y.iloc[val]
                return metric.score(model, Xv, yv, _part(w, val)), prediction_probe(model, Xv, y)
            jobs = [pool.submit(score, fit, val) for fit, val in splits]
            out["folds"], probes = map(list, zip(*(j.result() for j in jobs), strict=True))
            out["probe"] = probes[-1]
        if not np.isfinite(out["folds"]).all():
            raise ValueError(f"the {metric.name} is not a finite number: {out['folds']}")
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


if __name__ == "__main__":
    request_path, result_path = map(Path, sys.argv[1:3])
    result_path.write_text(json.dumps(evaluate(json.loads(request_path.read_text()))))
