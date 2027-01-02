# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "pyarrow", "scikit-learn", "scipy"]
# ///
"""Print the numbers an ML review needs from a train and a test file. Changes nothing.

    uv run measure.py train.csv test.csv label [feature ...]

Without features, every column but the label counts as one.
"""

import sys

import numpy as np
import pandas as pd
from pandas.util import hash_pandas_object
from scipy.stats import ks_2samp
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def read(path):
    return pd.read_parquet(path) if path.endswith((".parquet", ".pq")) else pd.read_csv(path)


def encode(df, cats, nums, one_hot):
    if one_hot:
        cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="?"),
                            OneHotEncoder(handle_unknown="ignore", max_categories=50))
        num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    else:
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        num = "passthrough"
    return make_column_transformer((cat, cats), (num, nums))


def alone(x, y, binary):
    """Cross-validated score of a small tree that sees only this column."""
    codes = x if pd.api.types.is_numeric_dtype(x) else pd.Series(pd.factorize(x)[0], x.index)
    tree = DecisionTreeClassifier if binary else DecisionTreeRegressor
    return cross_val_score(tree(max_depth=3, min_samples_leaf=20), codes.to_frame().fillna(-1e9), y,
                           cv=5, scoring="roc_auc" if binary else "r2").mean()


def short(value):
    return f"{value:.5g}" if isinstance(value, float) else str(value)[:30]


def spread(x):
    x = x.dropna()
    return f"{short(x.min())} .. {short(x.max())}" if len(x) else ""


def drift(a, b):
    a, b = a.dropna(), b.dropna()
    if a.empty or b.empty:
        return np.nan
    if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
        return ks_2samp(a, b).statistic
    p, q = a.value_counts(normalize=True), b.value_counts(normalize=True)
    return p.sub(q, fill_value=0).abs().sum() / 2


def main(train_path, test_path, label, *features):
    train, test = read(train_path), read(test_path)
    features = list(features) or [c for c in train if c != label]
    binary = train[label].nunique() == 2
    y, yt = train[label], test[label]
    if binary:
        y, yt = (y == y.max()).astype(int), (yt == y.max()).astype(int)
    train, test = train[y.notna()], test[yt.notna()]
    y, yt = y.dropna(), yt.dropna()
    print(f"rows: train {len(train):,}, test {len(test):,}")
    print(f"label mean: train {y.mean():.4g}, test {yt.mean():.4g}"
          + ("" if binary else f"; spread (sd) {y.std():.4g}, {yt.std():.4g}"))

    shared = [c for c in train if c in test]
    seen = set(hash_pandas_object(train[shared], index=False))  # ty: ignore[not-callable]
    copies = hash_pandas_object(test[shared], index=False).isin(seen)  # ty: ignore[not-callable]
    print(f"test rows identical to a train row in every column: {copies.sum():,} ({copies.mean():.1%})")
    print(f"repeated rows: {train.duplicated().sum():,} inside train, {test.duplicated().sum():,} inside test")

    rows = []
    for c in shared:
        a, b = train[c], test[c]
        common = a.value_counts(normalize=True).head(1)
        rows.append({
            "column": c + (" (label)" if c == label else "" if c in features else " (not a feature)"),
            "distinct": a.nunique(),
            "missing train": f"{a.isna().mean():.1%}", "missing test": f"{b.isna().mean():.1%}",
            "train range": spread(a), "test range": spread(b),
            "commonest": "".join(f"{short(v)} ({share:.0%})" for v, share in common.items()),
            "in train too": f"{b.dropna().isin(a.unique()).mean():.0%}",
            "drift": round(drift(a, b), 3),
            "alone": "" if c == label else round(alone(a, y, binary), 3),
        })
    print("\n" + pd.DataFrame(rows).to_csv(index=False, sep="|"), end="")
    print("\nin train too: share of test values that also occur in train. drift: 0 same, 1 disjoint."
          f"\nalone: {'ROC AUC' if binary else 'R2'} on train of a small tree given only that column.")

    nums = [c for c in features if pd.api.types.is_numeric_dtype(train[c])]
    cats = [c for c in features if c not in nums]
    models = {
        "constant": (DummyClassifier() if binary else DummyRegressor(strategy="median"), True),
        "linear": (LogisticRegression(max_iter=2000) if binary else Ridge(), True),
        "boosted trees": (HistGradientBoostingClassifier(random_state=0) if binary
                          else HistGradientBoostingRegressor(random_state=0), False),
    }
    metric = roc_auc_score if binary else mean_absolute_error
    draws = np.random.default_rng(0).integers(0, len(yt), (200, len(yt)))
    print(f"\n{'ROC AUC (higher is better)' if binary else 'mean absolute error (lower is better)'}"
          " on test, fitted on train, with a 95% range from resampling test rows:")
    for name, (model, one_hot) in models.items():
        fitted = make_pipeline(encode(train, cats, nums, one_hot), model).fit(train[features], y)
        p = fitted.predict_proba(test[features])[:, 1] if binary else fitted.predict(test[features])
        boot = [metric(yt.to_numpy()[d], p[d]) for d in draws]
        low, high = np.quantile(boot, [.025, .975])
        print(f"  {name:14} {metric(yt, p):.4g}  ({low:.4g} to {high:.4g})")


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
