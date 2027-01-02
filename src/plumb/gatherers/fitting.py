"""How well a model fits, and how it was set up: what the MLR3xx and MLR6xx checks look at.

What to look for comes from skore's automated checks
(https://docs.skore.probabl.ai/stable/user_guide/automated_checks.html). The code is plumb's
own, and differs where a fixed threshold would confuse chance with a finding: a gap has to be
larger than a 95% range explains, not only past a limit.
"""

from __future__ import annotations

import contextlib
import numbers
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import t as student
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OrdinalEncoder

from plumb.gatherers import closer
from plumb.gatherers.data import is_numeric
from plumb.refits import RefitPool

FOLDS = 5
SAMPLE = 10_000  # rows for measures that need no more
MOST_FEATURES = 1_000  # pairs of more features than this take too long
MOST_CATEGORIES = 250  # what HistGradientBoosting can hold, with room for missing


def needed(metric, reference: float, share: float, floor: float) -> float:
    """How far from ``reference`` counts as a real difference: ``share`` of it.

    A score between 0 and 1 also has to move by ``floor``, or nothing near 0 would pass. An
    error in the label's own units has no such floor, since 0.03 could be huge or nothing.
    """
    part = share * abs(reference)
    return max(floor, part) if metric.sign > 0 else part


def _part(weight: np.ndarray | None, rows: Any) -> np.ndarray | None:
    return None if weight is None else weight[rows]


# ------------------------------------------------------------------------ fit


def strong_model(task: str, X: pd.DataFrame) -> Pipeline:
    """Gradient boosting with default settings; text columns become categories."""
    text = [c for c in X.columns if not is_numeric(X[c])]
    codes = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                           encoded_missing_value=np.nan, max_categories=MOST_CATEGORIES)
    pre = ColumnTransformer([("text", codes, text)], remainder="passthrough")
    boost = HistGradientBoostingClassifier if task == "classification" \
        else HistGradientBoostingRegressor
    return make_pipeline(pre, boost(categorical_features=list(range(len(text))) or None,
                                    random_state=0))


def paired(metric, ours, theirs, y: pd.Series, w: np.ndarray | None,
           unit: np.ndarray | None) -> tuple[float, float | None]:
    """How much better ``theirs`` scores than ``ours`` on the same rows, and that gap's margin."""
    def gap(at):
        return metric.score(theirs, at, y.iloc[at], _part(w, at)) - \
            metric.score(ours, at, y.iloc[at], _part(w, at))
    return gap(np.arange(len(y))), closer.margin(gap, y, metric.classes, unit)


def blocks(order: pd.Series, unit: np.ndarray | None) -> np.ndarray:
    """Which of FOLDS equal runs of rows, in ``order``, each row is in. A unit stays whole, in the
    run where it first appears."""
    place = order.rank(method="first", na_option="bottom").to_numpy()
    if unit is not None:
        place = pd.Series(place).groupby(unit).transform("min").to_numpy()
    rank = pd.Series(place).rank(method="min").to_numpy() - 1
    return (rank * FOLDS // len(rank)).astype(int)


def folds(metric, model, X: pd.DataFrame, y: pd.Series, w: np.ndarray | None,
          order: pd.Series, unit: np.ndarray | None, jobs: int | None) -> dict[str, Any] | None:
    """Score the model on each fifth of train, trained on the rest.

    The fifths are runs of rows in ``order``, by time or as they lie in the file, because rows
    from one source or period usually sit together. Shuffled fifths would all look alike.
    A fold is uneven when it differs from the average of the others by more than their ranges
    explain. With five folds to compare, each comparison is held to 1%, so that about one steady
    model in twenty is flagged by chance. None when some fold can't be scored.
    """
    block = blocks(order, unit)
    parts = [np.flatnonzero(block == k) for k in range(FOLDS)]
    if any(len(p) == 0 for p in parts) or (
            metric.classes and any(y.iloc[p].nunique() < y.nunique() for p in parts)):
        return None
    splits = [(np.flatnonzero(block != k), parts[k]) for k in range(FOLDS)]

    def one(train: np.ndarray, held: np.ndarray, pool: RefitPool):
        m = pool.fit(model, X.iloc[train], y.iloc[train], _part(w, train))
        rows, mine, weight = closer.by_row(m, X.iloc[held]), y.iloc[held], _part(w, held)

        def score(at):
            return metric.score(rows, at, mine.iloc[at], _part(weight, at))
        return score(np.arange(len(held))), closer.margin(score, mine, metric.classes,
                                                          _part(unit, held))

    with RefitPool(jobs) as pool:
        got = [f.result() for f in [pool.submit(one, a, b, pool) for a, b in splits]]
    values = np.array([v for v, _ in got])
    if any(m is None for _, m in got):
        return None
    # closer.margin is a 95% range from GROUPS parts; widen it for five comparisons.
    freedom = closer.GROUPS - 1
    wider = student.ppf(1 - 0.05 / FOLDS / 2, freedom) / student.ppf(0.975, freedom)
    margins = np.array([m for _, m in got], dtype=float)
    def apart(k: int, among: list[int]) -> tuple[float, float]:
        rest = [i for i in among if i != k]
        limit = wider * np.sqrt(margins[k] ** 2 + (margins[rest] ** 2).sum() / len(rest) ** 2)
        return float(values[k] - values[rest].mean()), float(limit)

    # The most unusual first, then the others without it, or it would make them look unusual too.
    even = list(range(FOLDS))
    while len(even) > FOLDS // 2 + 1:
        gaps = {k: apart(k, even) for k in even}
        worst = max(even, key=lambda k: abs(gaps[k][0]) - gaps[k][1])
        if abs(gaps[worst][0]) <= gaps[worst][1]:
            break
        even.remove(worst)
    out = [{"fold": k + 1, "rows": len(parts[k]), "first": str(order.iloc[parts[k]].min()),
            "last": str(order.iloc[parts[k]].max()), "value": metric.show(values[k]),
            **metric.show_range(values[k], margins[k]), "apart": apart(k, even)[0],
            "uneven": k not in even} for k in range(FOLDS)]
    return {"folds": out, "mean": metric.show(float(values.mean())),
            "spread": float(values.std(ddof=1))}


def own_score(task: str, rows, y: pd.Series, w: np.ndarray | None) -> float | None:
    """The whole model on the measure that ``single_feature_scores`` gives each feature."""
    every = np.arange(len(y))
    if task != "classification":
        return float(r2_score(y, rows.predict(every), sample_weight=w))
    score = closer.two_class_score(rows, len(y))
    if score is not None:
        return float(roc_auc_score(y, score, sample_weight=w))
    if not hasattr(rows, "predict_proba"):
        return None
    return float(roc_auc_score(y, rows.predict_proba(every), multi_class="ovr",
                               labels=rows.classes_, sample_weight=w))


def class_shares(y: pd.Series, w: np.ndarray | None) -> dict[str, float]:
    weight = pd.Series(np.ones(len(y)) if w is None else w, index=y.index)
    total = weight.groupby(y, observed=True).sum()
    return {str(k): float(v) for k, v in (total / total.sum()).sort_values().items()}


def timed(fn: Callable[[], Any]) -> tuple[Any, float]:
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


# ------------------------------------------------------------------------ features


def correlated(X: pd.DataFrame, limit: float) -> list[dict[str, Any]] | None:
    """Pairs of number columns whose rank correlation is at least ``limit``, strongest first."""
    X = X[[c for c in X.columns if is_numeric(X[c])]]
    if not 2 <= X.shape[1] <= MOST_FEATURES:
        return None
    if len(X) > SAMPLE:
        X = X.sample(SAMPLE, random_state=0)
    r = X.astype(float).rank().corr().to_numpy()
    a, b = np.nonzero(np.triu(np.abs(np.nan_to_num(r)) >= limit, 1))
    pairs = [{"a": str(X.columns[i]), "b": str(X.columns[j]), "r": float(r[i, j])}
             for i, j in zip(a, b)]
    return sorted(pairs, key=lambda p: -abs(p["r"]))


def inside(model) -> tuple[Pipeline | None, Any]:
    """The steps before the last one, and the estimator that learns from the label."""
    model = getattr(model, "best_estimator_", model)
    if not isinstance(model, Pipeline):
        return None, model
    before = model[:-1] if len(model.steps) > 1 else None
    last = model.steps[-1][1]
    return before, getattr(last, "best_estimator_", last)


def _what_it_sees(before: Pipeline | None, X: pd.DataFrame) -> tuple[Any, list[str]] | None:
    """The columns as the last step gets them, with their names, on a sample of rows."""
    if len(X) > SAMPLE:
        X = X.sample(SAMPLE, random_state=0)
    seen = X if before is None else before.transform(X)
    if seen.shape[1] > MOST_FEATURES:
        return None
    if isinstance(seen, pd.DataFrame):
        return seen, [str(c) for c in seen.columns]
    names = [f"column {i + 1}" for i in range(seen.shape[1])]
    with contextlib.suppress(Exception):  # some transformers can't name what they make
        names = [str(n) for n in before.get_feature_names_out()] if before else names
    seen = seen.toarray() if sparse.issparse(seen) else np.asarray(seen)
    return pd.DataFrame(seen, columns=pd.RangeIndex(len(names))), names


def coefficient_scale(model, X: pd.DataFrame) -> dict[str, Any] | None:
    """How spread out a linear model's inputs are. Yes/no columns, such as one-hot, are left out."""
    before, last = inside(model)
    if not hasattr(last, "coef_"):
        return None
    got = _what_it_sees(before, X)
    if got is None:
        return None
    seen, names = got
    spread: list[dict[str, Any]] = []
    for i, name in enumerate(names):
        column = pd.to_numeric(seen.iloc[:, i], errors="coerce").dropna()
        if column.nunique() > 2:
            spread.append({"feature": name, "std": float(column.std())})
    return {"spread": sorted(spread, key=lambda r: -r["std"])}


def impurity_importance(model, X: pd.DataFrame) -> dict[str, Any] | None:
    """Built-in importance beside each feature's number of values; None if the model has none."""
    before, last = inside(model)
    importance = getattr(last, "feature_importances_", None)
    if importance is None:
        return None
    got = _what_it_sees(before, X)
    if got is None or len(got[1]) != len(importance):
        return None
    seen, names = got
    total = float(np.sum(importance)) or 1.0
    rows: list[dict[str, Any]] = [{"feature": name, "share": float(importance[i]) / total,
             "values": int(seen.iloc[:, i].nunique())} for i, name in enumerate(names)]
    return {"rows": len(seen), "features": sorted(rows, key=lambda r: -r["share"])}


# ------------------------------------------------------------------------ settings

# Settings worth trying for each kind of model, by class name. Those in one group do the same
# job, so trying any of them covers the group.
Groups = list[tuple[str, ...]]
_SIZE = ("max_depth", "max_leaf_nodes", "min_samples_leaf", "min_samples_split", "ccp_alpha")
_FOREST: Groups = [_SIZE, ("max_features",)]
_BOOST: Groups = [("learning_rate",), _SIZE]
_XGB: Groups = [("learning_rate", "eta"), ("max_depth", "max_leaves", "min_child_weight", "gamma"),
        ("n_estimators",)]
_LGB: Groups = [("learning_rate",), ("num_leaves", "max_depth", "min_child_samples"), ("n_estimators",)]
_BOTH_KINDS: dict[str, Groups] = {
    "DecisionTree": [_SIZE], "RandomForest": _FOREST, "ExtraTrees": _FOREST,
    "GradientBoosting": _BOOST, "HistGradientBoosting": _BOOST, "XGB": _XGB, "LGBM": _LGB,
    "KNeighbors": [("n_neighbors",)],
    "MLP": [("hidden_layer_sizes",), ("alpha",), ("learning_rate_init",)],
}
_ALPHA: Groups = [("alpha",)]
# scikit-learn 1.10 replaces LogisticRegression's C with alpha.
_LOGISTIC: Groups = [("alpha", "C")]
_C: Groups = [("C",)]
_SVM: Groups = [("C",), ("gamma", "kernel")]
WORTH_TUNING: dict[str, Groups] = {
    **{f"{name}{kind}": groups for kind in ("Classifier", "Regressor")
       for name, groups in _BOTH_KINDS.items()},
    "Ridge": _ALPHA, "RidgeClassifier": _ALPHA, "Lasso": _ALPHA,
    "ElasticNet": [("alpha",), ("l1_ratio",)],
    "LogisticRegression": _LOGISTIC, "LinearSVC": _C, "LinearSVR": _C, "SVC": _SVM, "SVR": _SVM,
}
# Changing one of these doesn't mean the model was tuned.
NOT_TUNING = {"random_state", "seed", "n_jobs", "nthread", "num_threads", "verbose", "verbosity",
              "max_iter", "tol", "warm_start", "class_weight", "scale_pos_weight", "is_unbalance",
              "enable_categorical", "categorical_features", "objective", "eval_metric",
              "importance_type", "device", "tree_method", "cache_size", "copy_X", "probability",
              "solver", "oob_score", "missing", "early_stopping", "early_stopping_rounds",
              "n_iter_no_change", "validation_fraction", "force_col_wise", "force_row_wise"}
# Where a setting can't go further, for libraries that don't say so themselves.
LIMITS = {"subsample": (0.0, 1.0), "colsample_bytree": (0.0, 1.0), "colsample_bylevel": (0.0, 1.0),
          "colsample_bynode": (0.0, 1.0), "reg_alpha": (0.0, None), "reg_lambda": (0.0, None),
          "gamma": (0.0, None), "min_child_weight": (0.0, None)}


def _searches(model) -> list[tuple[str, Any]]:
    """Each fitted search in the model: the model itself, or a step of its Pipeline."""
    steps = [("", model), *(model.steps if isinstance(model, Pipeline) else ())]
    return [(name, m) for name, m in steps
            if hasattr(m, "best_params_") and isinstance(getattr(m, "cv_results_", None), dict)
            and "params" in m.cv_results_ and hasattr(m, "estimator")]


def _is_number(v: Any) -> bool:
    return isinstance(v, numbers.Real) and not isinstance(v, (bool, np.bool_))


def _limit(estimator, setting: str, side: str) -> float | None:
    """The furthest a setting can go on one side, or None if it can always go further."""
    *steps, last = setting.split("__")
    for step in steps:
        estimator = estimator.get_params().get(step)
        if not hasattr(estimator, "get_params"):
            return None
    if type(estimator).__module__.split(".")[0] in ("xgboost", "lightgbm") and last in LIMITS:
        return LIMITS[last][side == "right"]
    allowed = getattr(estimator, "_parameter_constraints", {}).get(last, ())
    for one in allowed if isinstance(allowed, (list, tuple)) else ():
        if getattr(one, "closed", None) in (side, "both"):
            end = getattr(one, side, None)
            return None if end is None else float(end)
    return None


def search(model) -> dict[str, Any] | None:
    """What a hyperparameter search tried: settings that won at an edge, and ones left out."""
    found = _searches(model)
    if not found:
        return None
    edges, gaps, known = [], [], False
    for _, s in found:
        tried_all = s.cv_results_["params"]
        for name, best in s.best_params_.items():
            tried = [p[name] for p in tried_all if name in p]
            if not all(_is_number(v) for v in [best, *tried]) or len(set(tried)) < 2:
                continue
            low, high = min(tried), max(tried)
            for value, side, word in ((low, "left", "lowest"), (high, "right", "highest")):
                if best == value and _limit(s.estimator, name, side) != float(value):
                    edges.append({"setting": name, "best": float(best), "side": word,
                                  "tried": f"{low:g} to {high:g}"})
        settings = {name for p in tried_all for name in p}
        for prefix, step in _steps(s.estimator):
            groups = WORTH_TUNING.get(type(step).__name__)
            if groups is None:
                continue
            known = True
            mine = {n.removeprefix(prefix) for n in settings if n.startswith(prefix)}
            missing = _untouched(step, groups, mine)
            if missing:
                gaps.append({"model": type(step).__name__, "settings": missing})
    return {"edges": edges, "gaps": gaps if known else None}


def _steps(model) -> list[tuple[str, Any]]:
    if not isinstance(model, Pipeline):
        return [("", model)]
    return [(f"{name}__", step) for name, step in model.steps]


def _untouched(step, groups: Groups, touched: set[str]) -> list[str]:
    """One setting from each group that ``touched`` has none of."""
    has = step.get_params(deep=False)
    left = [[p for p in g if p in has] for g in groups if not touched & set(g)]
    return [g[0] for g in left if g]


def defaults(model) -> dict[str, Any] | None:
    """Estimators left at their default settings; None if a search ran or none is known."""
    if _searches(model):
        return None
    known = [step for _, step in _steps(model) if type(step).__name__ in WORTH_TUNING]
    if not known:
        return None
    out = []
    for step in known:
        usual = type(step)().get_params(deep=False)
        mine = step.get_params(deep=False)
        changed = {k for k, v in mine.items() if k not in NOT_TUNING
                   and not _same(v, usual.get(k))}
        if not changed:
            out.append({"model": type(step).__name__,
                        "settings": _untouched(step, WORTH_TUNING[type(step).__name__], set())})
    return {"models": [type(s).__name__ for s in known], "untuned": out}


def _same(a: Any, b: Any) -> bool:
    if a is b:
        return True
    try:
        # nan is XGBoost's default for a missing value.
        return bool(a == b) or bool(pd.isna(a) and pd.isna(b))
    except ValueError:  # arrays
        return False
