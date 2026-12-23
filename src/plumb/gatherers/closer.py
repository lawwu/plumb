"""A closer look at one test score: how sure it is, the top of the list, and single dates.

- **Range.** Delete-a-group jackknife: score the rows again with each twentieth of them left
  out. It needs no formula per metric and 20 scores, not hundreds. Rows about the same person
  or thing are left out together, so repeats don't make a score look surer than it is.
- **Alert budget.** What the highest-scored share of rows catches, when people can only look
  at so many.
- **Dates.** Each row's part in the score is worked out, then added up by date. A date is
  named if it hurts more than chance allows, more than dates usually vary, and enough to matter.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import t as student
from sklearn.base import (
    BaseEstimator,
    ClassifierMixin,
    RegressorMixin,
    is_classifier,
    is_regressor,
)

GROUPS = 20  # parts the rows are cut into for a range
FEWEST = 5  # with fewer parts than this, a range means little
SHUFFLES = 500
FEWEST_DATES = 8  # fewer can't show what is usual
UNUSUAL = 4.0  # robust standard deviations from the usual date


# ------------------------------------------------------------ saved predictions


class _Rows(BaseEstimator):
    """A model's predictions on ``X``, looked up by row number, so scoring part of ``X`` again
    doesn't predict again."""

    predict: Callable[[Any], np.ndarray]  # these three only if the model has them
    predict_proba: Callable[[Any], np.ndarray]
    decision_function: Callable[[Any], np.ndarray]

    def __init__(self, model=None, X=None):
        self.model, self.X = model, X
        if hasattr(model, "classes_"):
            self.classes_ = model.classes_
        for name in ("predict", "predict_proba", "decision_function"):
            if hasattr(model, name):
                setattr(self, name, self._lookup(name))

    def _lookup(self, name: str) -> Callable[[np.ndarray], np.ndarray]:
        kept: list[np.ndarray] = []

        def call(rows):
            if not kept:
                kept.append(np.asarray(getattr(self.model, name)(self.X)))
            return kept[0][rows]
        call.__name__ = name  # scikit-learn goes by it
        return call


class _ClassifierRows(ClassifierMixin, _Rows):
    pass


class _RegressorRows(RegressorMixin, _Rows):
    pass


def by_row(model, X) -> _Rows:
    kind = (_ClassifierRows if is_classifier(model) else
            _RegressorRows if is_regressor(model) else _Rows)
    return kind(model, X)


def two_class_score(rows: _Rows, n: int) -> np.ndarray | None:
    """How sure the model is of the second class, or None if it doesn't say."""
    if len(getattr(rows, "classes_", ())) != 2:
        return None
    for name in ("predict_proba", "decision_function"):
        if hasattr(rows, name):
            p = np.asarray(getattr(rows, name)(np.arange(n)), dtype=float)
            return p[:, 1] if p.ndim == 2 else p
    return None


# ------------------------------------------------------------------------ range


def about(df: pd.DataFrame, ids: list[str]) -> np.ndarray | None:
    """A number for what each row is about, or None when no two rows share one."""
    ids = [c for c in ids if c in df]
    if not ids:
        return None
    codes = df.groupby(ids, dropna=False, sort=False).ngroup().to_numpy()
    return codes if len(np.unique(codes)) < len(codes) else None


def _parts(y: pd.Series, classes: bool, unit: np.ndarray | None) -> np.ndarray | None:
    """Which part each row is left out with, or None if there is too little to go on."""
    rng = np.random.default_rng(0)
    label = pd.factorize(y)[0] if classes else np.zeros(len(y), dtype=int)
    unit = np.asarray(np.arange(len(y)) if unit is None else pd.factorize(unit)[0], dtype=int)
    if not len(unit):
        return None
    # With two classes, the rarer one decides how much there is to learn from.
    pairs = pd.DataFrame({"unit": unit, "label": label}).drop_duplicates()
    counts = pairs["label"].value_counts()
    n = min(GROUPS, int(counts.min()) if len(counts) == 2 else len(pairs))
    if n < FEWEST:
        return None
    # Deal out each class in turn, rarest first, so that every part gets its share of it.
    rarest = pairs["label"].map(counts).to_numpy()
    first = pairs.iloc[np.lexsort((rng.random(len(pairs)), pairs["label"], rarest))]
    first = first.drop_duplicates("unit")["unit"].to_numpy()
    part = np.empty(unit.max() + 1, dtype=int)
    part[first] = np.arange(len(first)) % n
    return part[unit]


def margin(score: Callable[[np.ndarray], Any], y: pd.Series, classes: bool,
           unit: np.ndarray | None = None) -> Any:
    """Half the width of a 95% range for ``score(row numbers)``, or None if it can't be told."""
    part = _parts(y, classes, unit)
    if part is None:
        return None
    n = part.max() + 1
    try:
        left_out = np.array([score(np.flatnonzero(part != k)) for k in range(n)], dtype=float)
    except (ValueError, ZeroDivisionError):  # a part held all there was of one class
        return None
    if not np.isfinite(left_out).all():
        return None
    error = np.sqrt((n - 1) / n * ((left_out - left_out.mean(axis=0)) ** 2).sum(axis=0))
    return student.ppf(0.975, n - 1) * error


# ----------------------------------------------------------------- alert budget


def caught(score: np.ndarray, positive: np.ndarray, weight: np.ndarray | None,
           shares: list[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """At each share of (weighted) rows flagged, highest score first: the share of positives
    caught, the number of rows flagged and the lowest score flagged.

    Rows with equal scores have no order, so a budget that ends among them gets its share of them.
    """
    w = np.asarray(np.ones(len(score)) if weight is None else weight, dtype=float)
    order = np.argsort(-score, kind="stable")
    s, w, hit = score[order], w[order], (w * positive)[order]
    last = np.append(np.flatnonzero(np.diff(s)), len(s) - 1)  # the last row of each score
    room = np.append(0, w.cumsum()[last])
    want = np.asarray(shares) * room[-1]
    total = hit.sum()
    found = np.interp(want, room, np.append(0, hit.cumsum()[last])) / (total or np.nan)
    rows = np.interp(want, room, np.append(0, last + 1))
    at = np.minimum(np.searchsorted(room[1:], want * (1 - 1e-12)), len(last) - 1)
    return found, rows, s[last[at]]


def flagged_rows(score: np.ndarray, weight: np.ndarray | None, share: float,
                 least: int) -> np.ndarray:
    """The rows an alert budget has room for, highest score first, and at least ``least``."""
    order = np.argsort(-score, kind="stable")
    w = np.asarray(np.ones(len(score)) if weight is None else weight, dtype=float)
    fits = int(np.searchsorted(w[order].cumsum(), share * w.sum() * (1 + 1e-12), side="right"))
    return order[:max(fits, least)]


# ------------------------------------------------------------------------ dates


def _auc_harm(score: np.ndarray, positive: np.ndarray, w: np.ndarray) -> np.ndarray:
    """What each row takes from the AUC, compared with the usual row of its class."""
    harm = np.zeros(len(score))
    for mine in (positive, ~positive):
        other = np.sort(score[~mine])
        total = np.append(0, w[~mine][np.argsort(score[~mine])].cumsum())
        below, upto = (total[np.searchsorted(other, score[mine], side)]
                       for side in ("left", "right"))
        beats = (below + upto) / 2 / total[-1]  # the share of the other class ranked below
        good = beats if mine is positive else 1 - beats
        harm[mine] = (np.average(good, weights=w[mine]) - good) * w[mine] / w[mine].sum()
    return harm


def harm(metric: str, rows: _Rows, score: np.ndarray | None, y: pd.Series, index: np.ndarray,
         weight: np.ndarray | None) -> np.ndarray:
    """How much each row in ``index`` drags the metric down. The rows add up to 0.

    Metrics without a sum behind them use the nearest one that has it: AUC for average
    precision, and errors counted equally for each class for F1.
    """
    w = np.asarray(np.ones(len(index)) if weight is None else weight[index], dtype=float)
    truth = y.iloc[index]
    if metric in ("roc_auc", "average_precision"):
        if score is None:
            raise ValueError("the model gives no scores")
        return _auc_harm(score[index], (truth == rows.classes_[1]).to_numpy(), w)
    guess = rows.predict(index)
    if metric in ("rmse", "r2", "mae"):
        loss = np.abs(guess - truth.to_numpy(dtype=float))
        loss = loss if metric == "mae" else loss ** 2
    else:
        loss = (guess != truth.to_numpy()).astype(float)
    kind = np.zeros(len(index), dtype=int) if metric in ("accuracy", "rmse", "r2", "mae") \
        else pd.factorize(truth)[0]
    total = np.maximum(np.bincount(kind, w), 1e-300)
    usual = np.bincount(kind, w * loss) / total
    return w * (loss - usual[kind]) / total[kind]


def dates_that_hurt(harms: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """The dates whose rows drag the score down more than chance and other dates explain."""
    names, code = np.unique(dates, return_inverse=True)
    if len(names) < FEWEST_DATES:
        return names[:0]
    size = np.sqrt(np.bincount(code))
    total = np.bincount(code, harms) / size  # comparable between busy and quiet dates
    rng = np.random.default_rng(0)
    chance = [(np.bincount(code, rng.permutation(harms)) / size).max() for _ in range(SHUFFLES)]
    middle = np.median(total)
    usual = 1.4826 * np.median(np.abs(total - middle))
    return names[(total > np.quantile(chance, 0.99)) & (total - middle > UNUSUAL * usual)]


def part_of_error(before: float, after: float, metric: str) -> float:
    """How much of what is wrong with a score a change puts right. Greater scores are better."""
    if metric in ("rmse", "mae"):
        room = -before
    elif metric == "r2":
        room = 1 - before
    else:
        room = min(before, 1 - before)
    return (after - before) / room if room > 0 else 0.0
