"""Load the declared train/test (and optional serving) data and measure it.

Everything here is a measurement, not a verdict: audits apply the thresholds.
Reuses scipy's two-sample KS test for drift and scikit-learn trees for the
single-feature leakage probe.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object
from scipy.stats import ks_2samp
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from plumb.gatherers.base import Gatherer

PII_NAME = re.compile(
    r"e[-_]?mail|ssn|social[-_]?security|phone|mobile|first[-_]?name|last[-_]?name|"
    r"full[-_]?name|^name$|street|address|zip[-_]?code|postcode|postal|date[-_]?of[-_]?birth|"
    r"^dob$|birth[-_]?date|passport|driver[-_]?licen|credit[-_]?card|card[-_]?number|"
    r"iban|ip[-_]?address|^ip$|latitude|longitude",
    re.IGNORECASE,
)
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.IGNORECASE)


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".feather":
        return pd.read_feather(path)
    if suffix in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def infer_task(y: pd.Series) -> str:
    if not is_numeric(y):  # text (object, or pandas 3's str), boolean or category
        return "classification"
    if pd.api.types.is_integer_dtype(y) and y.nunique() <= 20:
        return "classification"
    return "regression"


def is_numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


@dataclass
class ColumnSchema:
    name: str
    kind: str  # numeric | categorical | datetime
    min: float | None = None
    max: float | None = None
    categories: set | None = None
    null_rate: float = 0.0


@dataclass
class Dataset:
    train: pd.DataFrame
    test: pd.DataFrame
    serving: pd.DataFrame | None
    label: str
    time_column: str | None
    features: list[str]
    task: str
    n_rows: dict[str, int]
    schema: dict[str, ColumnSchema]
    conformance: list[dict[str, Any]]
    overlap: dict[str, Any]
    duplicates: dict[str, Any]
    leakage: list[dict[str, Any]]
    drift: list[dict[str, Any]]
    drift_against: str
    null_shift: list[dict[str, Any]]
    temporal: dict[str, Any] | None
    pii: list[dict[str, Any]]
    constant: list[str]
    id_like: list[str]
    warnings: list[str] = field(default_factory=list)


def _sample(df: pd.DataFrame, n: int) -> pd.DataFrame:
    return df.sample(n=n, random_state=0) if len(df) > n else df


def infer_schema(df: pd.DataFrame, cols: list[str]) -> dict[str, ColumnSchema]:
    schema = {}
    for c in cols:
        s = df[c]
        null_rate = float(s.isna().mean())
        if pd.api.types.is_datetime64_any_dtype(s):
            schema[c] = ColumnSchema(c, "datetime", null_rate=null_rate)
        elif is_numeric(s):
            schema[c] = ColumnSchema(
                c, "numeric", float(s.min()) if s.notna().any() else None,
                float(s.max()) if s.notna().any() else None, null_rate=null_rate,
            )
        else:
            schema[c] = ColumnSchema(
                c, "categorical", categories=set(s.dropna().astype(str).unique()),
                null_rate=null_rate,
            )
    return schema


def conformance(schema: dict[str, ColumnSchema], df: pd.DataFrame) -> list[dict[str, Any]]:
    """How each column of ``df`` departs from the schema inferred on train."""
    rows = []
    for c, sc in schema.items():
        if c not in df.columns:
            rows.append({"column": c, "issue": "missing column", "share": 1.0})
            continue
        s = df[c]
        n = max(len(s), 1)
        if sc.kind == "numeric":
            if not is_numeric(s):
                rows.append({"column": c, "issue": f"type changed to {s.dtype}", "share": 1.0})
                continue
            if sc.min is not None:
                out = ((s < sc.min) | (s > sc.max)).sum()
                if out:
                    rows.append({
                        "column": c, "issue": f"outside train range [{sc.min:g}, {sc.max:g}]",
                        "share": out / n,
                    })
        elif sc.kind == "categorical" and sc.categories is not None:
            unseen = (~s.dropna().astype(str).isin(sc.categories)).sum()
            if unseen:
                rows.append({"column": c, "issue": "categories unseen in train", "share": unseen / n})
        if sc.null_rate == 0 and s.isna().any():
            rows.append({"column": c, "issue": "nulls where train had none",
                         "share": float(s.isna().mean())})
    return rows


def _normalized(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in cols:
        s = df[c]
        out[c] = s.astype("float64") if is_numeric(s) else s.astype(str)
    return out


def _row_hashes(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    # pandas types this function as a plain object
    return hash_pandas_object(_normalized(df, cols), index=False)  # ty: ignore[not-callable]


def row_overlap(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    hits = _row_hashes(test, cols).isin(set(_row_hashes(train, cols)))
    return {"rows": int(hits.sum()), "share": float(hits.mean()) if len(hits) else 0.0}


def _encode(train: pd.Series, other: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    if is_numeric(train):
        fill = float(train.min()) - 1 if train.notna().any() else -1.0
        return (
            train.astype(float).fillna(fill).to_numpy().reshape(-1, 1),
            other.astype(float).fillna(fill).to_numpy().reshape(-1, 1),
        )
    cats = {v: i for i, v in enumerate(train.astype(str).unique())}
    enc = lambda s: s.astype(str).map(cats).fillna(-1).to_numpy().reshape(-1, 1)
    return enc(train), enc(other)


def single_feature_scores(
    train: pd.DataFrame, test: pd.DataFrame, features: list[str], label: str, task: str
) -> list[dict[str, Any]]:
    """Score each feature alone with a depth-3 tree, fit on train, scored on test."""
    out = []
    y_tr, y_te = train[label], test[label]
    for f in features:
        x_tr, x_te = _encode(train[f], test[f])
        try:
            if task == "classification":
                clf = DecisionTreeClassifier(max_depth=3, random_state=0).fit(x_tr, y_tr)
                proba = clf.predict_proba(x_te)
                if len(clf.classes_) == 2:
                    score = roc_auc_score(y_te, proba[:, 1])
                else:
                    score = roc_auc_score(y_te, proba, multi_class="ovr", labels=clf.classes_)
                metric = "AUC"
            else:
                reg = DecisionTreeRegressor(max_depth=3, random_state=0).fit(x_tr, y_tr)
                score, metric = r2_score(y_te, reg.predict(x_te)), "R²"
        except ValueError:
            continue
        out.append({"feature": f, "score": float(score), "metric": metric})
    return sorted(out, key=lambda r: -r["score"])


def drift(train: pd.DataFrame, other: pd.DataFrame, features: list[str]) -> list[dict[str, Any]]:
    rows = []
    for f in features:
        a, b = train[f].dropna(), other[f].dropna()
        if a.empty or b.empty:
            continue
        if is_numeric(a) and is_numeric(b):
            res = ks_2samp(a.astype(float), b.astype(float))
            rows.append({"feature": f, "method": "KS", "stat": float(res.statistic),
                         "p_value": float(res.pvalue)})
        else:
            p = a.astype(str).value_counts(normalize=True)
            q = b.astype(str).value_counts(normalize=True)
            tvd = 0.5 * p.subtract(q, fill_value=0).abs().sum()
            rows.append({"feature": f, "method": "TVD", "stat": float(tvd), "p_value": None})
    return sorted(rows, key=lambda r: -r["stat"])


def pii_columns(df: pd.DataFrame, cols: list[str]) -> list[dict[str, Any]]:
    hits = []
    for c in cols:
        if PII_NAME.search(c):
            hits.append({"column": c, "reason": "column name looks like personal data"})
            continue
        s = df[c]
        if not is_numeric(s):  # not "== object": pandas 3 reads text as its own str dtype
            sample = s.dropna().astype(str).head(200)
            if len(sample) and sample.map(lambda v: bool(EMAIL.match(v))).mean() > 0.5:
                hits.append({"column": c, "reason": "values look like email addresses"})
    return hits


class DataGatherer(Gatherer):
    name = "data"

    def gather(self, settings, artifacts) -> Dataset | None:
        dc = settings.data
        if not dc.configured:
            return None
        max_rows = settings.model.max_rows
        train_full, test_full = read_table(dc.train), read_table(dc.test)
        serving = read_table(dc.serving) if dc.serving else None
        for name, df in [("train", train_full), ("test", test_full)]:
            if dc.label not in df.columns:
                raise ValueError(f"label column {dc.label!r} not in {name} data")
        warnings = []
        if dc.time_column:
            for df in [train_full, test_full] + ([serving] if serving is not None else []):
                if dc.time_column in df.columns:
                    df[dc.time_column] = pd.to_datetime(df[dc.time_column], errors="coerce")

        exclude = {dc.label, dc.time_column, *dc.id_columns}
        features = dc.features or [c for c in train_full.columns if c not in exclude]
        missing = [f for f in features if f not in test_full.columns]
        if missing:
            warnings.append(f"features missing from test data: {missing}")
            features = [f for f in features if f not in missing]

        train, test = _sample(train_full, max_rows), _sample(test_full, max_rows)
        task = infer_task(train[dc.label])
        schema = infer_schema(train_full, features)
        other, against = (serving, "serving") if serving is not None else (test, "test")
        drift_rows = drift(train, other, [f for f in features if f in other.columns])

        nulls = []
        for f in features:
            if f in other.columns:
                delta = float(other[f].isna().mean() - train_full[f].isna().mean())
                nulls.append({"feature": f, "train": float(train_full[f].isna().mean()),
                              against: float(other[f].isna().mean()), "delta": delta})

        temporal = None
        tc = dc.time_column
        if tc and tc in train_full.columns and tc in test_full.columns:
            t_max, s_min = train_full[tc].max(), test_full[tc].min()
            temporal = {
                "train_min": str(train_full[tc].min()), "train_max": str(t_max),
                "test_min": str(s_min), "test_max": str(test_full[tc].max()),
                "test_before_train_end": float((test_full[tc] <= t_max).mean()),
            }

        id_like = [
            f for f in features
            if not pd.api.types.is_float_dtype(train_full[f])
            and train_full[f].nunique() > 0.95 * len(train_full)
        ]
        constant = [f for f in features if train_full[f].nunique(dropna=False) <= 1]
        dup_cols = [c for c in features + [dc.label] if c in train_full.columns]
        dups = train_full.duplicated(subset=dup_cols).sum()

        return Dataset(
            train=train, test=test, serving=serving, label=dc.label, time_column=tc,
            features=features, task=task,
            n_rows={"train": len(train_full), "test": len(test_full),
                    **({"serving": len(serving)} if serving is not None else {})},
            schema=schema,
            conformance=conformance(schema, other),
            overlap=row_overlap(train_full, test_full, features),
            duplicates={"rows": int(dups), "share": float(dups / max(len(train_full), 1))},
            leakage=single_feature_scores(train, test, features, dc.label, task),
            drift=drift_rows,
            drift_against=against,
            null_shift=nulls,
            temporal=temporal,
            pii=pii_columns(train_full, list(train_full.columns)),
            constant=constant,
            id_like=id_like,
            warnings=warnings,
        )
