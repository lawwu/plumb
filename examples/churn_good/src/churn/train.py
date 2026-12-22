"""Train the churn model on data before a cutoff date; test on data after it.

    python src/churn/train.py --cutoff 2025-07-01 --out models/model.joblib
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from churn.features import LABEL, TIME, preprocessor, select  # noqa: E402

SEED = 0
MIN_AUC = 0.70  # export gate (Rule #9)


def build_model():
    return make_pipeline(preprocessor(),
                         HistGradientBoostingClassifier(max_iter=200, random_state=SEED))


def temporal_split(df: pd.DataFrame, cutoff: str):
    """Rule #33: train before the cutoff, test after it."""
    t = pd.to_datetime(df[TIME])
    return df[t < cutoff], df[t >= cutoff]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cutoff", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    random.seed(SEED)
    np.random.seed(SEED)

    df = pd.read_csv("data/raw.csv")
    train, test = temporal_split(df, args.cutoff)
    model = build_model().fit(select(train), train[LABEL])
    auc = roc_auc_score(test[LABEL], model.predict_proba(select(test))[:, 1])
    baseline = DummyClassifier(strategy="prior").fit(select(train), train[LABEL])
    base_auc = roc_auc_score(test[LABEL], baseline.predict_proba(select(test))[:, 1])
    print(f"test AUC {auc:.3f} (baseline {base_auc:.3f})")
    if auc < MIN_AUC:
        raise SystemExit(f"AUC {auc:.3f} below export gate {MIN_AUC}")
    joblib.dump(model, args.out)
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)


if __name__ == "__main__":
    main()
