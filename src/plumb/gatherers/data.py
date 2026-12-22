"""Load the declared train/test (and optional serving) data and measure it.

Everything here is a measurement, not a verdict: audits apply the thresholds.
Reuses scipy's two-sample KS test for drift and scikit-learn trees for the
single-feature leakage probe.

Files are read one column at a time (``Table``), so an audit needs memory for its
largest column and a few numbers per row, not for the whole table. Only the samples
that the models see are held as full DataFrames.
"""

from __future__ import annotations

import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset
from pandas.util import hash_array, hash_pandas_object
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
CSV_CHUNK = 250_000  # rows parsed at a time
EXACT_INT = 2**53  # float64 holds every integer up to here


def read_table(path: Path) -> pd.DataFrame:
    """The whole file at once, for the research loop, which trains on all of it."""
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if suffix == ".feather":
        return pd.read_feather(path)
    if suffix in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t")
    return pd.read_csv(path)


def _csv_kind(s: pd.Series) -> str:
    if is_numeric(s):
        return "number"
    return "boolean" if pd.api.types.infer_dtype(s, skipna=True) == "boolean" else "text"


def _split_csv(path: Path, sep: str, scratch: Path) -> tuple[list[Path], dict[str, list[Path]]]:
    """Parse a CSV in chunks into Parquet files, with the types a full read would give.

    A chunk is typed by its own values, so a column of codes can parse as numbers until the
    first letter, turning 007 into 7. Columns like that are parsed again as text. Returns
    the files, and the files to use instead for those columns.
    """
    def write(name: str, columns: list[str] | None = None, **options) -> list[Path]:
        files = []
        # low_memory=False gives each column one type per chunk; Parquet can't hold a mix.
        with pd.read_csv(path, sep=sep, chunksize=CSV_CHUNK, low_memory=False,
                         **options) as chunks:
            for chunk in chunks:
                files.append(scratch / f"{name}-{len(files)}.parquet")
                for c in chunk.columns if columns is None else ():
                    if chunk[c].notna().any():
                        kinds.setdefault(c, set()).add(_csv_kind(chunk[c]))
                chunk[columns or chunk.columns].to_parquet(files[-1], index=False)
        return files

    kinds: dict[str, set[str]] = {}
    files = write("part")
    mixed = [c for c, seen in kinds.items() if len(seen) > 1]
    if not mixed:
        return files, {}
    return files, dict.fromkeys(mixed, write("text", mixed, dtype=dict.fromkeys(mixed, str)))


class Table:
    """A data file read one column at a time, with the types ``read_table`` gives.

    Parquet and Feather files are read in place. A CSV can't be read by column, so it
    is parsed in chunks into Parquet files in ``scratch`` first.
    """

    def __init__(self, path: Path, scratch: Path, time_column: str | None = None):
        self.time_column = time_column
        suffix = path.suffix.lower()
        self._csv = suffix not in {".parquet", ".pq", ".feather"}
        self._read = pd.read_feather if suffix == ".feather" else pd.read_parquet
        self._parts, self._as_text = [path], {}
        if self._csv:
            sep = "\t" if suffix in {".tsv", ".tab"} else ","
            self._parts, self._as_text = _split_csv(path, sep, scratch)
        kind = "feather" if suffix == ".feather" else "parquet"
        files = [pyarrow.dataset.dataset(p, format=kind, partitioning="hive")
                 for p in self._parts]
        self.columns: list[str] = list(files[0].schema.empty_table().to_pandas().columns)
        self.rows = sum(f.count_rows() for f in files)

    def __len__(self) -> int:
        return self.rows

    def __contains__(self, column: object) -> bool:
        return column in self.columns

    def __getitem__(self, column: str) -> pd.Series:
        s = self._column(column)
        return pd.to_datetime(s, errors="coerce") if column == self.time_column else s

    def _column(self, column: str) -> pd.Series:
        files = self._as_text.get(column, self._parts)
        parts = [self._read(p, columns=[column])[column] for p in files]
        if not self._csv:
            return parts[0].reset_index(drop=True)
        # A chunk with no values parses as numbers whatever the column holds, so leave
        # those out and let reindex fill them back in as missing.
        ends = np.cumsum([len(s) for s in parts])
        for s, end in zip(parts, ends, strict=True):
            s.index = pd.RangeIndex(end - len(s), end)
        s = pd.concat([s for s in parts if s.notna().any()] or parts).reindex(range(self.rows))
        # Parquet returns None for missing text and booleans where read_csv has NaN.
        return s.where(s.notna(), np.nan) if s.dtype == object else s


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
    categories: pd.Index | None = None
    null_rate: float = 0.0


@dataclass
class Dataset:
    train: pd.DataFrame
    test: pd.DataFrame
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


def _sample_rows(rows: int, n: int) -> np.ndarray:
    """The rows ``DataFrame.sample(n, random_state=0)`` picks, in its order; all if they fit."""
    if rows <= n:
        return np.arange(rows)
    return np.random.RandomState(0).choice(rows, size=n, replace=False)


# The checks below look up one column at a time, so ``df`` can be a DataFrame, a Table or
# a dict of columns.


def infer_schema(df: Mapping[str, pd.Series] | pd.DataFrame, cols: list[str]) -> dict[str, ColumnSchema]:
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
                c, "categorical", categories=pd.Index(s.dropna().astype(str).unique()),
                null_rate=null_rate,
            )
    return schema


def conformance(
    schema: dict[str, ColumnSchema], df: Mapping[str, pd.Series] | pd.DataFrame
) -> list[dict[str, Any]]:
    """How each column of ``df`` departs from the schema inferred on train."""
    rows = []
    for c, sc in schema.items():
        if c not in df:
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


def _mix(hashes: np.ndarray, s: pd.Series) -> None:
    """Fold a column into the row hashes, in place. 1, 1.0 and 1 in a nullable column agree."""
    # pandas types its hash functions as plain objects, hence the ignores.
    if is_numeric(s):
        values = s.astype("float64").to_numpy() + 0.0  # -0.0 becomes 0.0
        values[np.isnan(values)] = np.nan  # one bit pattern for missing
        h = hash_array(values)  # ty: ignore[not-callable]
        if pd.api.types.is_integer_dtype(s):
            big = ((s > EXACT_INT) | (s < -EXACT_INT)).fillna(False).to_numpy(dtype=bool)
            digits = s[big].to_numpy(dtype=object).astype(str).astype(object)
            h[big] = hash_array(digits)  # ty: ignore[not-callable]
    else:
        text = s.astype(str)
        h = hash_pandas_object(text, index=False).to_numpy()  # ty: ignore[not-callable]
    hashes *= np.uint64(1_000_003)
    hashes ^= h


def _row_hashes(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    hashes = np.zeros(len(df), dtype="uint64")
    for c in cols:
        _mix(hashes, df[c])
    return hashes


def _shared(train: np.ndarray, test: np.ndarray) -> dict[str, Any]:
    """How many test hashes are also in train. Sorts ``train`` in place: a set needs 10x more."""
    if not len(train) or not len(test):
        return {"rows": 0, "share": 0.0}
    train.sort()
    at = np.searchsorted(train, test).clip(max=len(train) - 1)
    hits = train[at] == test
    return {"rows": int(hits.sum()), "share": float(hits.mean())}


def row_overlap(train: pd.DataFrame, test: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    return _shared(_row_hashes(train, cols), _row_hashes(test, cols))


def _repeats(hashes: np.ndarray) -> int:
    hashes.sort()
    return int((hashes[1:] == hashes[:-1]).sum())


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


def drift(
    train: pd.DataFrame, other: Mapping[str, pd.Series] | pd.DataFrame, features: list[str]
) -> list[dict[str, Any]]:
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


def pii_columns(
    df: Mapping[str, pd.Series] | pd.DataFrame, cols: list[str]
) -> list[dict[str, Any]]:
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
        with tempfile.TemporaryDirectory(prefix="plumb-") as tmp:
            return self._measure(dc, settings.model.max_rows, Path(tmp))

    @staticmethod
    def _measure(dc, max_rows: int, tmp: Path) -> Dataset:
        tables = {}
        for name in ("train", "test", "serving"):
            if path := getattr(dc, name):
                (tmp / name).mkdir()
                tables[name] = Table(path, tmp / name, dc.time_column)
        train_full, test_full, serving = tables["train"], tables["test"], tables.get("serving")
        for name in ("train", "test"):
            if dc.label not in tables[name]:
                raise ValueError(f"label column {dc.label!r} not in {name} data")
        warnings = []

        exclude = {dc.label, dc.time_column, *dc.id_columns}
        features = dc.features or [c for c in train_full.columns if c not in exclude]
        missing = [f for f in features if f not in test_full]
        if missing:
            warnings.append(f"features missing from test data: {missing}")
            features = [f for f in features if f not in missing]

        # One pass over each file. Features go first and in the same order for both, because
        # the row hashes depend on the order.
        tc = dc.time_column
        schema: dict[str, ColumnSchema] = {}
        pii, constant, id_like, times, samples = {}, [], [], {}, {}
        hashes = {name: np.zeros(len(tables[name]), dtype="uint64") for name in ("train", "test")}
        for name, full in [("train", train_full), ("test", test_full)]:
            rows, sample = _sample_rows(len(full), max_rows), {}
            for c in dict.fromkeys([*features, *full.columns]):
                s = full[c]
                sample[c] = s.iloc[rows]
                if c == tc:
                    times[name] = s
                if c in features:
                    _mix(hashes[name], s)
                if name == "test":
                    continue
                pii[c] = pii_columns({c: s}, [c])
                if c not in features:
                    continue
                schema |= infer_schema({c: s}, [c])
                if pd.api.types.is_float_dtype(s):
                    sc = schema[c]  # its range says enough; counting distinct floats is costly
                    if sc.min is None or (sc.null_rate == 0 and sc.min == sc.max):
                        constant.append(c)
                    continue
                distinct = s.nunique()
                if distinct + (schema[c].null_rate > 0) <= 1:
                    constant.append(c)
                if distinct > 0.95 * len(full):
                    id_like.append(c)
            samples[name] = pd.DataFrame({c: sample[c] for c in full.columns})
        train, test = samples["train"], samples["test"]

        with_label = hashes["train"].copy()
        if dc.label not in features:
            _mix(with_label, train_full[dc.label])
        dups = _repeats(with_label)
        del with_label

        other, against = (serving, "serving") if serving is not None else (test, "test")
        conform, drift_rows, nulls = [], [], []
        for f in features:
            column = {f: other[f]} if f in other else {}
            conform += conformance({f: schema[f]}, column)
            if column:
                drift_rows += drift(train, column, [f])
                null_rate = float(column[f].isna().mean())
                nulls.append({"feature": f, "train": schema[f].null_rate, against: null_rate,
                              "delta": null_rate - schema[f].null_rate})

        temporal = None
        if len(times) == 2:
            t_max, s_min = times["train"].max(), times["test"].min()
            temporal = {
                "train_min": str(times["train"].min()), "train_max": str(t_max),
                "test_min": str(s_min), "test_max": str(times["test"].max()),
                "test_before_train_end": float((times["test"] <= t_max).mean()),
            }

        task = infer_task(train[dc.label])
        return Dataset(
            train=train, test=test, label=dc.label, time_column=tc,
            features=features, task=task,
            n_rows={name: len(full) for name, full in tables.items()},
            schema=schema,
            conformance=conform,
            overlap=_shared(hashes["train"], hashes["test"]),
            duplicates={"rows": dups, "share": float(dups / max(len(train_full), 1))},
            leakage=single_feature_scores(train, test, features, dc.label, task),
            drift=sorted(drift_rows, key=lambda r: -r["stat"]),
            drift_against=against,
            null_shift=nulls,
            temporal=temporal,
            pii=[hit for c in train_full.columns for hit in pii[c]],
            constant=constant,
            id_like=id_like,
            warnings=warnings,
        )
