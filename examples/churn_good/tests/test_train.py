import numpy as np
import pandas as pd

from churn.train import build_model, temporal_split


def _frame(n=200):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "signup_date": pd.date_range("2024-01-01", periods=n, freq="D"),
        "tenure_months": rng.integers(1, 72, n), "monthly_charges": rng.normal(70, 20, n),
        "support_tickets": rng.poisson(1, n), "last_login_days": rng.exponential(10, n),
        "noise_a": rng.normal(size=n), "noise_b": rng.normal(size=n),
        "noise_c": rng.uniform(size=n), "noise_d": rng.integers(0, 5, n),
        "contract": rng.choice(["month", "one_year"], n), "plan": "basic", "region": "north",
        "payment_method": "card", "churned": rng.integers(0, 2, n),
    })


def test_temporal_split_has_no_overlap():
    train, test = temporal_split(_frame(), "2024-05-01")
    assert train["signup_date"].max() < test["signup_date"].min()


def test_pipeline_end_to_end_is_deterministic():
    df = _frame()
    X, y = df.drop(columns=["churned", "signup_date"]), df["churned"]
    a = build_model().fit(X, y).predict_proba(X)
    b = build_model().fit(X, y).predict_proba(X)
    assert np.allclose(a, b)
