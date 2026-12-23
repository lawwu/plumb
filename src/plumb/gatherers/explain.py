"""Can the model's SHAP explanations be trusted? Two measurements.

**Related features.** Features that stand in for each other split their credit, so each
looks less important than what they share. Each feature is predicted from each other one
alone, by bin averages on held-out rows, which finds curved and categorical links that a
correlation misses. Features that predict each other well are explained as one group.

**Stability.** The model is refitted on resampled training rows and explained again, on the
same test rows. Importance that moves a lot says more about the sample than about the world.
The top reason given for each single row is compared too, which can change when the overall
importance doesn't.

Explanations are of the features as the project names them, before any encoding inside a
Pipeline, and need only its predictions, so they work for any model.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from plumb.gatherers.data import is_numeric
from plumb.refits import RefitPool

REFITS = 5
BACKGROUND = 100  # train rows each prediction is compared with
ROWS = 100  # test rows explained, fewer when there are many features
FEWEST_ROWS = 20
PREDICTIONS = 500_000  # about how many predictions one explanation may take
BATCH = 100_000  # predictions asked for at a time
BINS = 20
RELATED_ROWS = 4_000


# Importing one of these means the project explains its predictions.
EXPLAINERS = {"shap", "lime", "eli5", "captum", "interpret"}


def explains(code) -> bool:
    return any(m.top_imports & EXPLAINERS for m in getattr(code, "modules", {}).values())


def _draw(n: int, size: int, weight: np.ndarray | None, rng: np.random.Generator) -> np.ndarray:
    """Row numbers. Weighted rows are drawn as often as the rows they stand for would be."""
    if weight is None:
        return rng.choice(n, min(size, n), replace=False)
    return rng.choice(n, size, p=weight / weight.sum())


def _bins(s: pd.Series) -> np.ndarray:
    """Each value's bin: about BINS equal-sized ones, or the commonest categories."""
    if is_numeric(s):
        ranks = s.rank(method="average", pct=True).fillna(0).to_numpy(dtype=float)
        return np.ceil(ranks * BINS).astype(int)
    codes, _ = pd.factorize(s.astype(str))
    common = pd.Series(codes).value_counts().index[:BINS]
    return pd.Index(common).get_indexer(codes) + 1


def _targets(s: pd.Series) -> np.ndarray:
    """The columns to predict: ranks for a number, one per common category otherwise."""
    if is_numeric(s):
        r = s.rank(pct=True)
        return r.fillna(r.mean()).fillna(0).to_numpy(dtype=float)[:, None]
    return np.eye(BINS + 1)[_bins(s)]


def stand_ins(X: pd.DataFrame) -> np.ndarray:
    """How well each pair of features predict each other, 0 to 1: the better direction's R²."""
    n = len(X)
    bins = [_bins(X[c]) for c in X]
    targets = [_targets(X[c]) for c in X]
    owner = np.repeat(np.arange(len(targets)), [t.shape[1] for t in targets])
    Y = np.hstack(targets)
    fit = np.random.default_rng(0).permutation(n) < n // 2
    mean = Y[fit].mean(axis=0)
    sst = np.bincount(owner, ((Y[~fit] - mean) ** 2).sum(axis=0))
    strength = np.zeros((len(bins), len(bins)))
    for i, b in enumerate(bins):
        onehot = np.eye(BINS + 1)[b]
        rows = onehot[fit].sum(axis=0)[:, None]
        # A bin with few rows leans on the overall mean instead of its own.
        means = (onehot[fit].T @ Y[fit] + mean) / (rows + 1)
        sse = np.bincount(owner, ((Y[~fit] - means[b[~fit]]) ** 2).sum(axis=0))
        strength[i] = np.where(sst > 0, 1 - sse / np.where(sst > 0, sst, 1), 0)
    strength = np.clip(np.maximum(strength, strength.T), 0, 1)
    np.fill_diagonal(strength, 1)
    return strength


def related_groups(X: pd.DataFrame, least: float) -> list[list[str]]:
    """Features in groups whose every pair is linked by at least ``least``, most alone."""
    names = list(X.columns)
    if len(names) < 2:
        return [[n] for n in names]
    apart = squareform(1 - stand_ins(X), checks=False)
    label = fcluster(linkage(apart, "complete"), 1 - least + 1e-9, "distance")
    return [[n for n, g in zip(names, label, strict=True) if g == k] for k in dict.fromkeys(label)]


def _output(model) -> Callable[[pd.DataFrame], np.ndarray]:
    """What to explain: a two-class model's second probability, or every output."""
    def call(X):
        for method in ("predict_proba", "decision_function", "predict"):
            if hasattr(model, method):
                p = np.asarray(getattr(model, method)(X), dtype=float)
                return p[:, 1] if p.ndim == 2 and p.shape[1] == 2 else p
        raise ValueError(f"{type(model).__name__} can't predict")
    return call


def shap_values(model, background: pd.DataFrame, rows: pd.DataFrame,
                rng: np.random.Generator) -> np.ndarray:
    """SHAP values, rows x features x outputs.

    The calculation of SHAP's permutation explainer, in large batches because each call to a
    Pipeline is slow: features are switched from a background row's values to this row's, one
    by one, in a random order and then in its reverse, and each is credited with the changes in
    the prediction. That is exact when features act alone or in pairs.
    """
    pool = pd.concat([background, rows], ignore_index=True)
    n, m, b = len(rows), rows.shape[1], len(background)
    output = _output(model)
    order = rng.permuted(np.tile(np.arange(m), (n, 1)), axis=1)
    turn = order.argsort(axis=1)  # when each feature is switched

    def predict(row: np.ndarray, on: np.ndarray) -> np.ndarray:
        """The mean over the background, for each (row number, features switched) pair."""
        # Cells hold row numbers of ``pool``, so text, categories and missing values stay intact.
        cells = np.where(on[:, None, :], b + row[:, None, None], np.arange(b)[None, :, None])
        cells = cells.reshape(-1, m)
        X = pd.DataFrame({c: pool[c].array.take(cells[:, k]) for k, c in enumerate(pool)})
        return output(X).reshape(len(row), b, -1).mean(axis=1)

    steps = np.arange(1, m)[None, :, None]
    on = np.concatenate([turn[:, None, :] < steps, turn[:, None, :] >= steps], axis=1)
    on, row = on.reshape(-1, m), np.repeat(np.arange(n), 2 * (m - 1))
    batch = max(BATCH // b, 1)
    full = output(rows).reshape(n, 1, -1)
    none = np.broadcast_to(output(background).reshape(b, -1).mean(axis=0), full.shape)
    parts = [predict(row[k:k + batch], on[k:k + batch]) for k in range(0, len(row), batch)]
    middle = np.concatenate(parts or [np.empty((0, full.shape[2]))]).reshape(
        n, 2, m - 1, full.shape[2])
    forward = np.diff(np.concatenate([none, middle[:, 0], full], axis=1), axis=1)
    back = -np.diff(np.concatenate([full, middle[:, 1], none], axis=1), axis=1)
    return np.take_along_axis((forward + back) / 2, turn[:, :, None], axis=1)


def _shares(values: np.ndarray, groups: list[list[int]]) -> np.ndarray:
    """Each group's share of the importance: mean |the sum of its features' SHAP values|."""
    size = np.array([np.abs(values[:, g].sum(axis=1)).mean(axis=0).sum() for g in groups])
    return size / size.sum() if size.sum() > 0 else size


def _top_reasons(values: np.ndarray, groups: list[list[int]], flagged: bool) -> np.ndarray:
    """The group of features that did most for each row's prediction."""
    push = np.stack([values[:, g].sum(axis=1) for g in groups], axis=1)
    return (push[:, :, 0] if flagged else np.abs(push).sum(axis=2)).argmax(axis=1)


def _resample(y: pd.Series, classes: bool, rng: np.random.Generator) -> np.ndarray:
    """A bootstrap sample's rows. Within each class, so that a rare one can't vanish."""
    parts = [np.flatnonzero(y == v) for v in y.unique()] if classes else [np.arange(len(y))]
    return np.concatenate([rng.choice(p, len(p)) for p in parts])


def measure(model, X_tr, y_tr, X_te, w_tr, w_te, *, classes: bool, related: float,
            jobs: int | None, refit: bool = True, flagged: bool = False) -> dict[str, Any]:
    """``flagged``: the test rows are ones the model scored high enough to act on, so the reason
    for each is what raised its score most, not what moved it most in either direction."""
    rng = np.random.default_rng(0)
    names = list(X_tr.columns)
    background = X_tr.iloc[_draw(len(X_tr), BACKGROUND, w_tr, rng)]
    n = min(ROWS, max(PREDICTIONS // ((2 * len(names) + 1) * BACKGROUND), FEWEST_ROWS))
    rows = X_te.iloc[_draw(len(X_te), n, w_te, rng)]

    groups = related_groups(X_tr.iloc[_draw(len(X_tr), RELATED_ROWS, None, rng)], related)
    index = [[names.index(f) for f in g] for g in groups]
    samples = [_resample(y_tr, classes, rng) for _ in range(REFITS if refit else 0)]
    with RefitPool(jobs) as pool:
        def explain(sample):
            m = model if sample is None else pool.fit(
                model, X_tr.iloc[sample], y_tr.iloc[sample], None if w_tr is None else w_tr[sample])
            # The same orders every time, so only the model differs.
            return shap_values(m, background, rows, np.random.default_rng(1))
        asked = [pool.submit(explain, s) for s in (None, *samples)]
        saved, *others = [j.result() for j in asked]

    share = _shares(saved, index)
    every = np.array([share, *(_shares(v, index) for v in others)])
    alone = _shares(saved, [[j] for j in range(len(names))])
    place = (-every).argsort(axis=1, kind="stable").argsort(axis=1) + 1
    places = place.T.tolist()  # each group's place in every model
    found: list[dict[str, Any]] = [{
        "features": g, "share": float(share[k]), "low": float(every[:, k].min()),
        "high": float(every[:, k].max()),
        "best_place": min(places[k]), "worst_place": max(places[k]),
        "alone": {names[j]: float(alone[j]) for j in index[k]},
    } for k, g in enumerate(groups)]
    top = _top_reasons(saved, index, flagged)
    kept = np.array([_top_reasons(v, index, flagged) == top for v in others]).reshape(-1, len(rows))
    reasons = [{"features": groups[k], "rows": int((top == k).sum()),
                "kept": float(kept[:, top == k].mean()) if len(others) else None}
               for k in np.argsort(-np.bincount(top), kind="stable") if (top == k).any()]
    return {"flagged": flagged, "reasons": reasons,
            "kept": float(kept.mean()) if len(others) else None,
            "always_kept": float(kept.all(axis=0).mean()) if len(others) else None,
            "groups": sorted(found, key=lambda r: -r["share"]), "refits": len(others),
            "rows": len(rows), "background": len(background), "related": related}
