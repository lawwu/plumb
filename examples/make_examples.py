"""Generate the example projects' data and models.

    uv run python examples/make_examples.py

churn_good   time-ordered churn data; its own train.py splits by date, gates on
             AUC before saving, and also trains a "previous" model for Rule #24.
churn_leaky  the same population with planted problems: a label-derived column,
             an email column, duplicated rows, a random split of time-ordered
             data, and a scaler fit before the split.

The synthetic population has four pure-noise columns and one irrelevant one
(payment_method) so feature-minimization has something real to find.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
SEED = 7


def customers(n: int, start: str, end: str, rng: np.random.Generator,
              charge_shift: float = 0.0) -> pd.DataFrame:
    t0, t1 = pd.Timestamp(start), pd.Timestamp(end)
    frac = rng.random(n)
    dates = pd.DatetimeIndex(t0 + (t1 - t0) * frac)
    contract = rng.choice(["month", "one_year", "two_year"], n, p=[0.55, 0.25, 0.20])
    tenure = rng.integers(1, 72, n)
    monthly = rng.normal(70 + charge_shift, 20, n).clip(15, 150).round(2)
    tickets = rng.poisson(1.2, n)
    last_login = rng.exponential(12, n).round()
    region = rng.choice(["north", "south", "east", "west"], n)
    plan = rng.choice(["basic", "plus", "pro"], n, p=[0.5, 0.3, 0.2])
    age_band = rng.choice(["18-29", "30-44", "45-64", "65+"], n, p=[0.25, 0.35, 0.3, 0.1])
    payment = rng.choice(["card", "bank", "check"], n, p=[0.5, 0.3, 0.2])
    logit = (
        -1.0 - 0.035 * tenure + 0.015 * (monthly - 70) + 0.3 * tickets
        + 1.1 * (contract == "month") - 0.8 * (contract == "two_year")
        + 1.2 * (last_login > 21) + 0.9 * ((tickets >= 3) & (contract == "month"))
        + 0.3 * (region == "south") + 0.2 * (plan == "basic") + 0.4 * frac
    )
    churned = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame({
        "customer_id": np.arange(n) + 100_000,
        "signup_date": dates.normalize(),
        "tenure_months": tenure,
        "monthly_charges": monthly,
        "support_tickets": tickets,
        "last_login_days": last_login,
        "contract": contract,
        "plan": plan,
        "region": region,
        "age_band": age_band,
        "payment_method": payment,
        "noise_a": rng.normal(size=n).round(4),
        "noise_b": rng.normal(size=n).round(4),
        "noise_c": rng.uniform(size=n).round(4),
        "noise_d": rng.integers(0, 5, n),
        "churned": churned,
    })
    return df.sort_values("signup_date").reset_index(drop=True)


def run(args: list[str], cwd: Path) -> None:
    print("$", " ".join(args), f"(in {cwd.name})")
    subprocess.run([sys.executable, *args], cwd=cwd, check=True)


def main() -> None:
    rng = np.random.default_rng(SEED)

    good = HERE / "churn_good"
    (good / "data").mkdir(exist_ok=True)
    (good / "models").mkdir(exist_ok=True)
    customers(8000, "2024-01-01", "2025-12-31", rng).to_csv(good / "data/raw.csv", index=False)
    # A serving sample from the following two months, with prices up ~8%.
    serving = customers(1200, "2026-01-01", "2026-02-28", rng, charge_shift=6.0)
    serving.drop(columns=["churned"]).to_csv(good / "data/serving.csv", index=False)
    run(["src/churn/train.py", "--cutoff", "2025-01-01", "--out", "models/previous.joblib"], good)
    run(["src/churn/train.py", "--cutoff", "2025-07-01", "--out", "models/model.joblib"], good)

    leaky = HERE / "churn_leaky"
    (leaky / "data").mkdir(exist_ok=True)
    df = customers(8000, "2024-01-01", "2025-12-31", rng)
    df.insert(1, "customer_email", [f"user{i}@example.com" for i in df["customer_id"]])
    # A column recorded after the outcome: the account-closed flag mirrors churn.
    flip = rng.random(len(df)) < 0.03
    df["account_closed_flag"] = np.where(flip, 1 - df["churned"], df["churned"])
    # Re-imported rows from a second export: ~8% duplicates.
    df = pd.concat([df, df.sample(frac=0.08, random_state=1)], ignore_index=True)
    df.to_csv(leaky / "data/churn.csv", index=False)
    run(["train_model.py"], leaky)


if __name__ == "__main__":
    main()
