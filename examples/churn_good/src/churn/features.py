"""Feature definitions shared by training and serving (Rule #32)."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

NUMERIC = [
    "tenure_months", "monthly_charges", "support_tickets", "last_login_days",
    "noise_a", "noise_b", "noise_c", "noise_d",
]
CATEGORICAL = ["contract", "plan", "region", "payment_method"]
FEATURES = NUMERIC + CATEGORICAL
LABEL = "churned"
TIME = "signup_date"


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", "passthrough", NUMERIC),
    ])


def select(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise KeyError(f"missing feature columns: {missing}")
    return df[FEATURES]
