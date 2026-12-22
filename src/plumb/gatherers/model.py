"""Load the declared model and measure it on the declared data.

Reuses scikit-learn throughout: scorers, Dummy baselines, permutation
importance, ``clone`` for refits. XGBoost and LightGBM models come in through
``plumb.adapters``, which makes them speak the same estimator protocol. Each
measurement is independent; one that fails is recorded in ``errors`` so only
the audits that need it report an error.

Loading a model unpickles it, which runs code: plumb only loads paths named in
the target's own plumb.toml, so audit only projects you trust.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import get_scorer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from plumb import adapters
from plumb.gatherers import explain
from plumb.gatherers.base import Gatherer
from plumb.gatherers.data import Dataset, is_numeric
from plumb.refits import RefitPool, greedy_drop

# name -> (sklearn scorer, sign to turn the scorer's value back into the metric)
METRICS = {
    "roc_auc": ("roc_auc", 1), "accuracy": ("accuracy", 1), "f1": ("f1", 1),
    "f1_macro": ("f1_macro", 1), "balanced_accuracy": ("balanced_accuracy", 1),
    "average_precision": ("average_precision", 1), "r2": ("r2", 1),
    "rmse": ("neg_root_mean_squared_error", -1), "mae": ("neg_mean_absolute_error", -1),
}
MIN_SLICE = 30
MAX_SLICE_GROUPS = 20


@dataclass
class Metric:
    name: str
    scorer: str
    sign: int

    def score(self, model, X, y, weight=None) -> float:
        """Greater is better, always (the sklearn scorer convention)."""
        return float(get_scorer(self.scorer)(model, X, y, sample_weight=weight))

    def show(self, value: float | None) -> float | None:
        return None if value is None else self.sign * value


@dataclass
class ModelEval:
    model_type: str
    metric: Metric
    features: list[str]
    framework: str = "sklearn"
    weighted: bool = False  # scores count each test row by its weight
    refit_params: str | None = None  # where a native booster's refit parameters came from
    value: float | None = None  # scorer value (greater is better)
    baselines: dict[str, float] = field(default_factory=dict)
    slices: list[dict[str, Any]] = field(default_factory=list)
    sensitive: list[dict[str, Any]] = field(default_factory=list)
    staleness: list[dict[str, Any]] | None = None
    finite: dict[str, Any] | None = None
    latency: dict[str, float] | None = None
    reproducibility: dict[str, Any] | None = None
    minimization: dict[str, Any] | None = None
    explanation: dict[str, Any] | None = None  # None when the project doesn't explain its model
    previous: dict[str, Any] | None = None
    errors: dict[str, str] = field(default_factory=dict)


def _choose_metric(name: str | None, task: str, model, y: pd.Series) -> Metric:
    if name is None:
        if task == "classification":
            binary = y.nunique() == 2 and hasattr(model, "predict_proba")
            name = "roc_auc" if binary else "accuracy"
        else:
            name = "r2"
    if name not in METRICS:
        raise ValueError(f"unknown metric {name!r}; use one of {sorted(METRICS)}")
    scorer, sign = METRICS[name]
    return Metric(name, scorer, sign)


def _features_for(model, ds: Dataset, configured: list[str], weight: str | None) -> list[str]:
    if configured:
        return configured
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        names = [str(n) for n in names]
        if weight in names:
            raise ValueError(f"the model was trained on the weight column {weight!r} as a feature. "
                             "Weights often follow the label, so this can leak it")
        missing = [n for n in names if n not in ds.train.columns]
        if missing:
            raise ValueError(f"the model was trained on features the data lacks: {missing[:5]}")
        return names
    return ds.features


def _simple_model(task: str, X: pd.DataFrame):
    num = [c for c in X.columns if is_numeric(X[c])]
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", max_categories=30)), cat),
    ])
    est = LogisticRegression(max_iter=1000) if task == "classification" else Ridge()
    return make_pipeline(pre, est)


def _neutralize(X: pd.DataFrame, cols: list[str], ref: pd.DataFrame) -> pd.DataFrame:
    """Replace columns with a constant from train: the model can't use them, the schema holds."""
    X = X.copy()
    for c in cols:
        s = ref[c]
        if is_numeric(s):
            X[c] = s.median()
        else:
            mode = s.mode(dropna=True)
            X[c] = mode.iloc[0] if len(mode) else s.iloc[0]
    return X


def _predictions(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X), dtype=float)
    return np.asarray(model.predict(X))


def _part(weight: np.ndarray | None, rows) -> np.ndarray | None:
    return None if weight is None else weight[rows]


def _groups(metric: Metric, model, X, y, col: pd.Series, overall: float,
            weight: np.ndarray | None) -> list[dict]:
    rows = []
    for value, n in col.astype(str).value_counts().head(MAX_SLICE_GROUPS).items():
        if n < MIN_SLICE:
            continue
        mask = (col.astype(str) == value).to_numpy()
        try:
            v = metric.score(model, X[mask], y[mask], w := _part(weight, mask))
        except (ValueError, ZeroDivisionError):  # one class only, or only weights of 0
            continue
        row = {"group": value, "n": int(n), "value": metric.show(v), "gap": overall - v}
        if hasattr(model, "predict") and y.nunique() == 2:
            pred = model.predict(X[mask])
            pos = max(y.unique())
            row["positive_rate"] = float(np.average(pred == pos, weights=w))
        rows.append(row)
    return rows


class ModelGatherer(Gatherer):
    name = "model"

    def gather(self, settings, artifacts) -> ModelEval | None:
        mc = settings.model
        ds: Dataset | None = artifacts.get("data")
        if not mc.configured:
            return None
        if ds is None or not hasattr(ds, "train"):
            raise RuntimeError("a [model] needs [data] train, test and label, and they loaded")
        raw = adapters.load_model(mc.path, mc.framework, mc.params)
        features = _features_for(raw, ds, settings.data.features, settings.data.weight)
        X_tr, y_tr = ds.train[features], ds.train[ds.label]
        X_te, y_te = ds.test[features], ds.test[ds.label]
        w_tr, w_te = ds.train_weight, ds.test_weight
        model = adapters.adapt(raw, X_tr)
        metric = _choose_metric(mc.metric, ds.task, model, y_tr)
        ev = ModelEval(adapters.describe(raw), metric, features,
                       framework=adapters.framework_of(raw), weighted=w_te is not None,
                       refit_params=getattr(raw, "params_source_", None))

        def measure(key: str, fn):
            try:
                fn()
            except Exception as e:  # one failed measurement must not sink the rest
                ev.errors[key] = f"{type(e).__name__}: {e}"

        def _value():
            ev.value = metric.score(model, X_te, y_te, w_te)
        measure("value", _value)

        def _baselines():
            dummy = DummyClassifier(strategy="prior") if ds.task == "classification" \
                else DummyRegressor()
            ev.baselines["dummy"] = metric.score(
                dummy.fit(X_tr, y_tr, sample_weight=w_tr), X_te, y_te, w_te)
            simple = adapters.fit(_simple_model(ds.task, X_tr), X_tr, y_tr, w_tr)
            ev.baselines["simple"] = metric.score(simple, X_te, y_te, w_te)
        measure("baselines", _baselines)

        def _slices():
            overall = ev.value if ev.value is not None else metric.score(model, X_te, y_te, w_te)
            for kind, cols in [("slices", settings.data.slices),
                               ("sensitive", settings.data.sensitive)]:
                rows = []
                for c in cols:
                    if c not in ds.test.columns:
                        raise KeyError(f"{kind} column {c!r} not in test data")
                    for r in _groups(metric, model, X_te, y_te, ds.test[c], overall, w_te):
                        rows.append({"column": c, **r})
                setattr(ev, kind, rows)
        measure("slices", _slices)

        def _staleness():
            tc = ds.time_column
            if not tc or tc not in ds.test.columns:
                return
            t = ds.test[tc]
            buckets = pd.qcut(t.rank(method="first"), 4, labels=False)
            rows = []
            for b in range(4):
                mask = (buckets == b).to_numpy()
                v = metric.score(model, X_te[mask], y_te[mask], _part(w_te, mask))
                rows.append({"bucket": b + 1, "from": str(t[mask].min()), "to": str(t[mask].max()),
                             "n": int(mask.sum()), "value": metric.show(v)})
            ev.staleness = rows
        measure("staleness", _staleness)

        def _finite():
            p = _predictions(model, X_te)
            bad = int(np.size(p) - np.isfinite(p).sum()) if p.dtype.kind in "fc" else 0
            ev.finite = {"values": int(np.size(p)), "non_finite": bad}
        measure("finite", _finite)

        def _latency():
            batch = X_te.head(1000)
            t0 = time.perf_counter()
            model.predict(batch)
            per_row = (time.perf_counter() - t0) * 1000 / max(len(batch), 1)
            singles = []
            for i in range(min(20, len(X_te))):
                t0 = time.perf_counter()
                model.predict(X_te.iloc[[i]])
                singles.append((time.perf_counter() - t0) * 1000)
            ev.latency = {"batch_ms_per_row": per_row,
                          "single_row_ms_p50": float(np.median(singles))}
        measure("latency", _latency)

        if mc.refit:
            def _repro():
                a = adapters.fit(clone(model), X_tr, y_tr, w_tr)
                b = adapters.fit(clone(model), X_tr, y_tr, w_tr)
                pa, pb = _predictions(a, X_te), _predictions(b, X_te)
                same = bool(np.allclose(pa, pb, equal_nan=True)) if pa.dtype.kind in "fc" \
                    else bool((pa == pb).all())
                ev.reproducibility = {
                    "identical_refits": same,
                    "refit_value": metric.show(metric.score(a, X_te, y_te, w_te)),
                    "refit_score": metric.score(a, X_te, y_te, w_te),
                    "artifact_value": metric.show(ev.value),
                }
            measure("reproducibility", _repro)

        if mc.refit:
            measure("minimization", lambda: self._minimize(
                ev, model, ds, X_tr, y_tr, X_te, y_te, settings.tol("feature_drop"),
                mc.max_refits, mc.refit_jobs))

        if mc.explain or (mc.explain is None and explain.explains(artifacts.get("code"))):
            def _explanation():
                ev.explanation = explain.measure(
                    model, X_tr, y_tr, X_te, w_tr, w_te, classes=ds.task == "classification",
                    related=settings.tol("related_features"), jobs=mc.refit_jobs, refit=mc.refit)
            measure("explanation", _explanation)

        if mc.previous:
            def _previous():
                prev = adapters.load_model(mc.previous, mc.framework, mc.params)
                pf = _features_for(prev, ds, settings.data.features, settings.data.weight)
                prev = adapters.adapt(prev, ds.train[pf])
                pv = metric.score(prev, ds.test[pf], y_te, w_te)
                new_pred, old_pred = model.predict(X_te), prev.predict(ds.test[pf])
                if ds.task == "classification":
                    disagree = float(np.average(new_pred != old_pred, weights=w_te))
                else:
                    mean = np.average(y_te, weights=w_te)
                    scale = float(np.sqrt(np.average((y_te - mean) ** 2, weights=w_te))) or 1.0
                    disagree = float(np.average(np.abs(new_pred - old_pred), weights=w_te) / scale)
                ev.previous = {"value": metric.show(pv), "score": pv,
                               "delta": (ev.value or 0) - pv, "disagreement": disagree}
            measure("previous", _previous)
        return ev

    @staticmethod
    def _minimize(ev: ModelEval, model, ds: Dataset, X_tr, y_tr, X_te, y_te, tol: float,
                  max_refits: int, jobs: int | None = None):
        """Greedy backward elimination: the smallest feature set within ``tol`` of the full model.

        Selection never sees the test set. Train is split into fit and validation
        (the latest 20% by time when there is a time column, else a seeded random
        20%). Candidates go weakest-first by permutation importance on validation;
        each is neutralized (set to its train median or mode), the model refit on
        the fit part, and the feature stays dropped if the validation metric is
        still within ``tol`` of the full model's. Refitting, not just permuting,
        matters: a model retrained without a feature can recover its signal from
        correlated ones, which permutation importance can't see.

        The chosen set is then confirmed once on test: full and minimal models
        refit on all of train, both scored on test.

        Trials run in parallel (``plumb.refits``); the verdicts are the sequential ones.
        """
        metric = ev.metric
        n = len(X_tr)
        k = max(int(n * 0.2), 1)
        if ds.time_column and ds.time_column in ds.train.columns:
            order = np.argsort(ds.train[ds.time_column].to_numpy(), kind="stable")
            split = "latest 20% of train by time"
        else:
            order = np.random.default_rng(0).permutation(n)
            split = "random 20% of train (seed 0)"
        Xf, yf = X_tr.iloc[order[:-k]], y_tr.iloc[order[:-k]]
        Xv, yv = X_tr.iloc[order[-k:]], y_tr.iloc[order[-k:]]
        w_tr, w_te = ds.train_weight, ds.test_weight
        wf, wv = _part(w_tr, order[:-k]), _part(w_tr, order[-k:])

        with RefitPool(jobs) as pool:
            def rank():
                base = pool.fit(model, Xf, yf, wf)
                imp = permutation_importance(base, Xv, yv, scoring=metric.scorer, n_repeats=5,
                                             random_state=0, sample_weight=wv)
                return metric.score(base, Xv, yv, wv), sorted(
                    zip(ev.features, map(float, imp.importances_mean)), key=lambda t: t[1])

            def val_without(cols: list[str]) -> float:
                m = pool.fit(model, _neutralize(Xf, cols, Xf), yf, wf)
                return metric.score(m, _neutralize(Xv, cols, Xf), yv, wv)

            def test_without(cols: list[str]) -> float:
                m = pool.fit(model, _neutralize(X_tr, cols, X_tr), y_tr, w_tr)
                return metric.score(m, _neutralize(X_te, cols, X_tr), y_te, w_te)

            confirm_full = pool.submit(test_without, [])
            full, ranked = pool.submit(rank).result()
            dropped, rows = greedy_drop(ranked, val_without, full, tol, max_refits - 1, pool)
            full_test = confirm_full.result()
            min_test = pool.submit(test_without, dropped).result() if dropped else full_test

        refits = 1 + len(rows)  # the full model on the fit part, then one per trial
        trail = [{"feature": f, "val_importance": importance, "value_without": metric.show(score),
                  "loss_vs_full": full - score, "dropped": drop}
                 for f, importance, score, drop in rows]
        ev.minimization = {
            "tolerance": tol,
            "selected_on": split,
            "validation_rows": k,
            "full_value": metric.show(full_test),
            "minimal_value": metric.show(min_test),
            "test_loss": full_test - min_test,
            "holds_on_test": full_test - min_test <= tol,
            "n_features": len(ev.features),
            "removable": dropped,
            "keep": [f for f in ev.features if f not in dropped],
            "refits": refits + 2,
            "exhausted": refits >= max_refits,
            "trail": trail,
        }
