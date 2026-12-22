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

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit

from plumb import adapters
from plumb.config import load
from plumb.gatherers.data import infer_task, read_table
from plumb.gatherers.model import _choose_metric
from plumb.refits import RefitPool

BOOTSTRAPS = 200
SEED = 0


def load_builder(code_root: Path, spec: str):
    """Import ``path/to/file.py:function`` from ``code_root``."""
    file, _, name = spec.rpartition(":")
    path = code_root / file
    sys.path[:0] = [str(path.parent), str(code_root / "src"), str(code_root)]
    module_spec = importlib.util.spec_from_file_location("plumb_research_target", path)
    module = importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name] = module
    module_spec.loader.exec_module(module)
    return getattr(module, name)


def feature_columns(columns: list[str], data) -> list[str]:
    if data.features:
        return data.features
    hidden = {data.label, data.time_column, *data.id_columns}
    return [c for c in columns if c not in hidden]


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


def evaluate(request: dict) -> dict:
    t0 = time.perf_counter()
    settings = load(Path(request["root"]))
    data, rc = settings.data, settings.research
    train = read_table(data.train)
    features = feature_columns(list(train.columns), data)
    X, y = train[features], train[data.label]
    task = infer_task(y)

    build = load_builder(Path(request["code_root"]), rc.build)
    first = adapters.adapt(build(), X)
    metric = _choose_metric(request.get("metric") or settings.model.metric, task, first, y)
    out = {"metric": metric.name, "sign": metric.sign}

    if request["mode"] == "test":
        test = read_table(data.test)
        with RefitPool(1) as pool:
            model = pool.fit(first, X, y)
        Xt, yt = test[features], test[data.label]
        out["score"] = metric.score(model, Xt, yt)
        # The same rows every time, so two versions' draws can be subtracted pairwise.
        rng = np.random.default_rng(SEED)
        draws = []
        for _ in range(BOOTSTRAPS):
            i = rng.integers(0, len(yt), len(yt))
            one_class = task == "classification" and yt.iloc[i].nunique() < 2
            draws.append(None if one_class else metric.score(model, Xt.iloc[i], yt.iloc[i]))
        out["draws"] = draws
    else:
        times = train[data.time_column] if data.time_column else None
        splits = folds(rc.folds, task, y, times)
        if request["mode"] == "last-fold":
            splits = splits[-1:]
        with RefitPool(settings.model.refit_jobs) as pool:
            def score(fit, val):
                model = pool.fit(first, X.iloc[fit], y.iloc[fit])
                return metric.score(model, X.iloc[val], y.iloc[val])
            jobs = [pool.submit(score, fit, val) for fit, val in splits]
            out["folds"] = [j.result() for j in jobs]
        if not np.isfinite(out["folds"]).all():
            raise ValueError(f"the {metric.name} is not a finite number: {out['folds']}")
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return out


if __name__ == "__main__":
    request_path, result_path = map(Path, sys.argv[1:3])
    result_path.write_text(json.dumps(evaluate(json.loads(request_path.read_text()))))
