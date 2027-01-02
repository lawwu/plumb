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
from plumb.gatherers import closer, explain, fitting
from plumb.gatherers.base import Gatherer
from plumb.gatherers.data import Dataset, group_labels, is_numeric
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
ALERT_SHARES = (0.001, 0.01, 0.05, 0.1)
MOSTLY_LATER = 0.05  # the share of test rows that may fall inside the training period
ALERT_SHARE = 0.01  # shown first when plumb.toml names none


@dataclass
class Metric:
    name: str
    scorer: str
    sign: int

    @property
    def classes(self) -> bool:
        return self.name not in ("r2", "rmse", "mae")

    def score(self, model, X, y, weight=None) -> float:
        """Greater is better, always (the sklearn scorer convention)."""
        return float(get_scorer(self.scorer)(model, X, y, sample_weight=weight))

    def show(self, value: float | None) -> float | None:
        return None if value is None else self.sign * value

    def show_range(self, value: float, margin: float | None) -> dict[str, float]:
        """The lowest and highest value to show, kept to what the metric can be."""
        if margin is None:
            return {}
        ends = sorted((self.sign * (value - margin), self.sign * (value + margin)))
        lowest = -np.inf if self.name == "r2" else 0.0
        highest = np.inf if self.sign < 0 else 1.0
        return {"low": max(ends[0], lowest), "high": min(ends[1], highest)}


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
    # Recall and lift for the rows scored highest; None unless there are two classes and a score.
    alerts: dict[str, Any] | None = None
    slices: list[dict[str, Any]] = field(default_factory=list)
    sensitive: list[dict[str, Any]] = field(default_factory=list)
    staleness: list[dict[str, Any]] | None = None
    dates: dict[str, Any] | None = None  # single dates that drag the test score down
    change: dict[str, Any] | None = None  # quality lost to overfitting, and to time
    finite: dict[str, Any] | None = None
    latency: dict[str, float] | None = None
    reproducibility: dict[str, Any] | None = None
    minimization: dict[str, Any] | None = None
    explanation: dict[str, Any] | None = None  # None when the project doesn't explain its model
    previous: dict[str, Any] | None = None
    # From plumb.gatherers.fitting. None when the model or data has nothing to measure.
    fit: dict[str, Any] | None = None  # the score on train beside the one on test
    strong: dict[str, Any] | None = None  # against gradient boosting with default settings
    speed: dict[str, Any] | None = None  # against the linear baseline
    folds: dict[str, Any] | None = None
    dominant: dict[str, Any] | None = None  # the best single feature beside the whole model
    classes: dict[str, float] | None = None  # each class's share of train, rarest first
    correlated: list[dict[str, Any]] | None = None
    search: dict[str, Any] | None = None
    defaults: dict[str, Any] | None = None
    scale: dict[str, Any] | None = None  # spread of a linear model's inputs
    impurity: dict[str, Any] | None = None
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


def _part(weight: np.ndarray | None, rows: Any) -> np.ndarray | None:
    return None if weight is None else weight[rows]


def _groups(metric: Metric, rows, y, col: pd.Series, overall: float, weight: np.ndarray | None,
            unit: np.ndarray | None, train_rows: dict[str, int] | None) -> list[dict]:
    out = []
    labels = group_labels(col)
    for value, n in labels.value_counts().head(MAX_SLICE_GROUPS).items():
        if n < MIN_SLICE:
            continue
        mine = np.flatnonzero(labels == value)

        def score(part, mine=mine):
            at = mine[part]
            return metric.score(rows, at, y.iloc[at], _part(weight, at))
        try:
            v = score(np.arange(len(mine)))
        except (ValueError, ZeroDivisionError):  # one class only, or only weights of 0
            continue
        margin = closer.margin(score, y.iloc[mine], metric.classes, _part(unit, mine))
        row = {"group": value, "n": int(n), "value": metric.show(v), "gap": overall - v,
               "n_train": None if train_rows is None else train_rows.get(str(value), 0),
               **metric.show_range(v, margin)}
        if margin is not None:
            row["could_be_chance"] = bool(v + margin >= overall)
        if hasattr(rows, "predict") and y.nunique() == 2:
            pos = max(y.unique())
            row["positive_rate"] = float(np.average(rows.predict(mine) == pos,
                                                    weights=_part(weight, mine)))
        out.append(row)
    return out


def _quarters(t: pd.Series) -> np.ndarray:
    """Which quarter of the test rows, by time, each row is in; -1 with no time.

    No date is split between two quarters, unless there are too few dates for that.
    """
    q = pd.qcut(t.rank(method="first"), 4, labels=False)
    day = t.dt.normalize() if hasattr(t, "dt") else t
    if day.nunique() >= 2 * closer.FEWEST_DATES:
        q = q.groupby(day).transform("min")
    return q.fillna(-1).to_numpy(dtype=int)


def _bad_dates(metric: Metric, rows, y: pd.Series, t: pd.Series, weight: np.ndarray | None,
               least: float) -> dict[str, Any]:
    """The dates that drag down their quarter of the test period, worst first."""
    score = closer.two_class_score(rows, len(y))
    quarter, day = _quarters(t), t.dt.strftime("%Y-%m-%d").to_numpy(dtype=object)

    def value(at):
        try:
            return metric.score(rows, at, y.iloc[at], _part(weight, at))
        except (ValueError, ZeroDivisionError):  # one class only
            return None

    found, quarters, checked = [], [], 0
    for q in range(4):
        at = np.flatnonzero(quarter == q)
        before = value(at) if len(at) else None
        if before is None or not np.isfinite(before):
            continue
        checked += len(np.unique(day[at]))
        harms = closer.harm(metric.name, rows, score, y, at, weight)
        names = []
        for d in closer.dates_that_hurt(harms, day[at]):
            after = value(at[day[at] != d])
            if after is None:
                continue
            gain = closer.part_of_error(before, after, metric.name)
            if gain < least:
                continue
            names.append(d)
            found.append({"date": d, "quarter": q + 1, "n": int((day[at] == d).sum()),
                          "with": metric.show(before), "without": metric.show(after),
                          "gain": gain})
        if names:
            quarters.append({"quarter": q + 1, "dates": names, "with": metric.show(before),
                             "without": metric.show(value(at[~np.isin(day[at], names)]))})
    return {"found": sorted(found, key=lambda r: -r["gain"]), "quarters": quarters,
            "checked": checked}


def _time_or_fit(metric: Metric, model, X, y, w, X_te, y_te, w_te, unit, unit_te) -> dict[str, Any]:
    """Split the fall from training rows to test rows into its two causes.

    The model is trained again on 80% of train. How much worse it does on the other 20%, from the
    same period, is overfitting. How much worse again it does on test, which is later, is time.
    """
    n = len(X)
    of = np.arange(n) if unit is None else unit
    names = np.unique(of)
    away = np.random.default_rng(0).choice(names, max(len(names) // 5, 1), replace=False)
    held = np.isin(of, away)
    m = adapters.fit(clone(model), X[~held], y[~held], _part(w, ~held))

    def score(X, y, w, unit, sure=True):
        rows = closer.by_row(m, X)

        def part(at):
            return metric.score(rows, at, y.iloc[at], _part(w, at))
        return part(np.arange(len(X))), (closer.margin(part, y, metric.classes, unit)
                                         if sure else None)

    seen, _ = score(X[~held], y[~held], _part(w, ~held), None, sure=False)
    same, same_margin = score(X[held], y[held], _part(w, held), _part(unit, held))
    later, later_margin = score(X_te, y_te, w_te, unit_te)
    margin = None if same_margin is None or later_margin is None else \
        float(np.hypot(same_margin, later_margin))
    return {"seen": metric.show(seen),
            "same_period": {"value": metric.show(same), **metric.show_range(same, same_margin)},
            "later": {"value": metric.show(later), **metric.show_range(later, later_margin)},
            "rows": int(held.sum()), "overfitting": seen - same, "time": same - later,
            "time_margin": margin}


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

        rows, every = closer.by_row(model, X_te), np.arange(len(X_te))
        unit = closer.about(ds.test, settings.data.id_columns)

        def measure(key: str, fn, *checks: str):
            """Run ``fn`` unless every check that reads its result is ignored."""
            if checks and settings.ignore.issuperset(checks):
                return
            try:
                fn()
            except Exception as e:  # one failed measurement must not sink the rest
                ev.errors[key] = f"{type(e).__name__}: {e}"

        def _value():
            ev.value = metric.score(rows, every, y_te, w_te)
        measure("value", _value)

        def _alerts():
            score = closer.two_class_score(rows, len(X_te))
            if score is None or y_te.nunique() != 2:
                return
            positive = (y_te == rows.classes_[1]).to_numpy()
            share = mc.alert_budget or ALERT_SHARE
            shares = sorted(x for x in {*ALERT_SHARES, share} if x * len(X_te) >= 1 or x == share)
            found, flagged, cutoff = closer.caught(score, positive, w_te, shares)
            margin = closer.margin(
                lambda k: closer.caught(score[k], positive[k], _part(w_te, k), shares)[0],
                y_te, True, unit)
            rate = float(np.average(positive, weights=w_te))
            ev.alerts = {"share": share, "chosen": mc.alert_budget is not None, "base_rate": rate,
                         "positives": int(positive.sum()), "at": [{
                             "share": x, "rows": float(flagged[k]), "cutoff": float(cutoff[k]),
                             "recall": float(found[k]), "lift": float(found[k] / x),
                             "precision": float(found[k] * rate / x),
                             **({} if margin is None else {
                                 "low": max(float(found[k] - margin[k]), 0.0),
                                 "high": min(float(found[k] + margin[k]), 1.0)}),
                         } for k, x in enumerate(shares)]}
        measure("alerts", _alerts)

        def _baselines():
            dummy = DummyClassifier(strategy="prior") if ds.task == "classification" \
                else DummyRegressor()
            ev.baselines["dummy"] = metric.score(
                dummy.fit(X_tr, y_tr, sample_weight=w_tr), X_te, y_te, w_te)
            simple, seconds["linear fit"] = fitting.timed(
                lambda: adapters.fit(_simple_model(ds.task, X_tr), X_tr, y_tr, w_tr))
            linear.append(simple)
            ev.baselines["simple"] = metric.score(simple, X_te, y_te, w_te)
        linear: list[Any] = []
        seconds: dict[str, float] = {}
        measure("baselines", _baselines)

        def _fit():
            if ev.value is None:
                raise RuntimeError(ev.errors.get("value", "the model has no score on test"))

            def on_test(at):
                return metric.score(rows, at, y_te.iloc[at], _part(w_te, at))
            ev.fit = {"train": metric.score(model, X_tr, y_tr, w_tr), "test": ev.value,
                      "margin": closer.margin(on_test, y_te, metric.classes, unit)}
            dummy = DummyClassifier(strategy="prior") if ds.task == "classification" \
                else DummyRegressor()
            ev.fit["dummy_train"] = metric.score(
                dummy.fit(X_tr, y_tr, sample_weight=w_tr), X_tr, y_tr, w_tr)
        measure("fit", _fit, "overfitting", "underfitting")

        def _strong():
            strong = adapters.fit(fitting.strong_model(ds.task, X_tr), X_tr, y_tr, w_tr)
            theirs = closer.by_row(strong, X_te)
            gain, margin = fitting.paired(metric, rows, theirs, y_te, w_te, unit)
            ev.strong = {"value": metric.score(theirs, every, y_te, w_te), "gain": gain,
                         "margin": margin}
        measure("strong", _strong, "strong-baseline")

        def _dominant():
            whole = fitting.own_score(ds.task, rows, y_te, w_te)
            alone = [r for r in ds.leakage if r["feature"] in features]
            if whole is not None and len(features) > 1 and alone:
                ev.dominant = {"whole": whole, "features": alone}
        measure("dominant", _dominant, "dominant-feature")

        def _setup():
            if ds.task == "classification":
                ev.classes = fitting.class_shares(y_tr, w_tr)
            ev.search, ev.defaults = fitting.search(raw), fitting.defaults(raw)
        measure("setup", _setup, "rare-classes", "search-edge", "search-gaps", "default-settings")

        def _correlated():
            ev.correlated = fitting.correlated(X_tr, settings.tol("correlation"))
        measure("correlated", _correlated, "correlated-features")

        def _scale():
            ev.scale = fitting.coefficient_scale(model, X_tr)
        measure("scale", _scale, "coefficient-scale")

        def _impurity():
            ev.impurity = fitting.impurity_importance(model, X_tr)
        measure("impurity", _impurity, "impurity-importance")

        def _slices():
            overall = ev.value if ev.value is not None else metric.score(rows, every, y_te, w_te)
            for kind, cols in [("slices", settings.data.slices),
                               ("sensitive", settings.data.sensitive)]:
                found = []
                for c in cols:
                    if c not in ds.test.columns:
                        raise KeyError(f"{kind} column {c!r} not in test data")
                    for r in _groups(metric, rows, y_te, ds.test[c], overall, w_te, unit,
                                     ds.group_rows.get(c)):
                        found.append({"column": c, **r})
                setattr(ev, kind, found)
        measure("slices", _slices)

        def _staleness():
            tc = ds.time_column
            if not tc or tc not in ds.test.columns:
                return
            t = ds.test[tc]
            quarter = _quarters(t)
            kept = []
            for b in range(4):
                at = np.flatnonzero(quarter == b)
                if not len(at):
                    continue
                v = metric.score(rows, at, y_te.iloc[at], _part(w_te, at))
                kept.append({"bucket": b + 1, "from": str(t.iloc[at].min()),
                             "to": str(t.iloc[at].max()), "n": len(at), "value": metric.show(v)})
            ev.staleness = kept
        measure("staleness", _staleness)

        def _dates():
            tc = ds.time_column
            if tc and tc in ds.test.columns:
                ev.dates = _bad_dates(metric, rows, y_te, ds.test[tc], w_te,
                                      settings.tol("date_effect"))
        measure("dates", _dates, "bad-dates")

        def _change():
            late = ds.temporal
            if late is None or late["test_before_train_end"] > MOSTLY_LATER:
                return
            ev.change = _time_or_fit(metric, model, X_tr, y_tr, w_tr, X_te, y_te, w_te,
                                     closer.about(ds.train, settings.data.id_columns), unit)
        if mc.refit:
            measure("change", _change, "time-or-overfitting")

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
                a, seconds["fit"] = fitting.timed(
                    lambda: adapters.fit(clone(model), X_tr, y_tr, w_tr))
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
            measure("reproducibility", _repro, "training-reproducible", "slower-than-baseline")

        def _speed():
            _, seconds["predict"] = fitting.timed(lambda: model.predict(X_te))
            if not linear:
                raise RuntimeError(ev.errors.get("baselines", "no linear model to compare with"))
            _, seconds["linear predict"] = fitting.timed(lambda: linear[0].predict(X_te))
            gain, margin = fitting.paired(metric, closer.by_row(linear[0], X_te), rows, y_te,
                                          w_te, unit)
            ev.speed = {"seconds": seconds, "gain": gain, "margin": margin}
        measure("speed", _speed, "slower-than-baseline")

        if mc.refit:
            def _folds():
                tc = ds.time_column
                # The index is the row's place in the file, also when only a sample was read.
                order = ds.train[tc] if tc and tc in ds.train else \
                    pd.Series(ds.train.index + 1, index=ds.train.index)
                ev.folds = fitting.folds(metric, model, X_tr, y_tr, w_tr, order,
                                         closer.about(ds.train, settings.data.id_columns),
                                         mc.refit_jobs)
            measure("folds", _folds, "uneven-folds")

        if mc.refit:
            measure("minimization", lambda: self._minimize(
                ev, model, ds, X_tr, y_tr, X_te, y_te, settings.tol("feature_drop"),
                mc.max_refits, mc.refit_jobs), "feature-minimization")

        if mc.explain or (mc.explain is None and explain.explains(artifacts.get("code"))):
            def _explanation():
                score = closer.two_class_score(rows, len(X_te))
                flagged = mc.alert_budget is not None and score is not None
                show = closer.flagged_rows(score, w_te, mc.alert_budget, explain.FEWEST_ROWS) \
                    if flagged else every
                ev.explanation = explain.measure(
                    model, X_tr, y_tr, X_te.iloc[show], w_tr, _part(w_te, show), flagged=flagged,
                    classes=ds.task == "classification",
                    related=settings.tol("related_features"), jobs=mc.refit_jobs, refit=mc.refit)
            measure("explanation", _explanation, "related-features", "explanation-stability",
                    "row-reasons")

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
