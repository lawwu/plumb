"""Write the three test projects: readmit and eta have planted faults, tickets has none.

    uv run python docs/ml-review/make_projects.py <folder>

What was planted is in answer-key.md. Each project's own train.py makes its data splits and model.
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PINS = "numpy=={}\npandas=={}\nscikit-learn=={}\njoblib=={}\n"
FILES = {}

# ------------------------------------------------------------------ readmit: planted faults

FILES["readmit"] = {
"docs/brief.md": """# Readmission call list

Every morning the discharge team gets a list of the patients who went home the day before.
Nurses phone the 40 with the highest risk of coming back within 30 days of going home.

New patients arrive every day, and most people on the list have never stayed with us before.
""",
"docs/columns.md": """# Columns

`data/stays.csv`, one row per hospital stay, from the admissions system:

| Column | Meaning |
| --- | --- |
| stay_id, patient_id | Identifiers |
| admit_date, discharge_date | Dates of the stay |
| age | Age in years at admission |
| distance_km | From home to the hospital |
| n_diagnoses | Diagnoses coded during the stay |
| n_medications | Medicines on the discharge letter |
| bmi | Body mass index, measured at admission |

`data/visits.csv`, one row per outpatient visit: patient_id, visit_date.

Built in `src/build.py`: length_of_stay (days), prior_stays (stays that ended before this
one started), clinic_visits_30d (outpatient visits around the discharge).
""",
"src/build.py": '''"""Build the modelling table from stays and outpatient visits."""

import numpy as np
import pandas as pd

WINDOW = 30  # days
NUMERIC = ["age", "distance_km", "n_diagnoses", "n_medications", "bmi", "length_of_stay",
           "prior_stays", "clinic_visits_30d"]


def load():
    stays = pd.read_csv("data/stays.csv", parse_dates=["admit_date", "discharge_date"])
    visits = pd.read_csv("data/visits.csv", parse_dates=["visit_date"])
    return stays.sort_values(["patient_id", "admit_date"]), visits


def clinic_visits(stays, visits):
    pairs = stays[["stay_id", "patient_id", "discharge_date"]].merge(visits, on="patient_id")
    days = (pairs["visit_date"] - pairs["discharge_date"]).dt.days
    counts = pairs[days.between(0, WINDOW)].groupby("stay_id").size()
    return stays["stay_id"].map(counts).fillna(0).astype(int)


def build():
    stays, visits = load()
    by_patient = stays.groupby("patient_id")
    stays["length_of_stay"] = (stays["discharge_date"] - stays["admit_date"]).dt.days
    stays["prior_stays"] = by_patient.cumcount()
    stays["clinic_visits_30d"] = clinic_visits(stays, visits)

    next_admit = by_patient["admit_date"].shift(-1)
    days_to_next = (next_admit - stays["admit_date"]).dt.days
    stays["readmitted"] = np.where(days_to_next <= WINDOW, 1, 0)

    # The last weeks have no known outcome yet.
    known = stays["discharge_date"] <= stays["admit_date"].max() - pd.Timedelta(days=WINDOW)
    return stays[known].reset_index(drop=True)
''',
"src/train.py": '''"""Train the readmission model.   python src/train.py"""

import json

import joblib
from build import NUMERIC, build
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = build()
scaler = StandardScaler()
df[NUMERIC] = scaler.fit_transform(df[NUMERIC])

train, test = train_test_split(df, test_size=0.25, stratify=df["readmitted"])
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

simple = LogisticRegression(max_iter=1000).fit(train[NUMERIC], train["readmitted"])
model = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, n_jobs=-1)
model.fit(train[NUMERIC], train["readmitted"])

scores = {name: round(roc_auc_score(test["readmitted"], m.predict_proba(test[NUMERIC])[:, 1]), 3)
          for name, m in {"logistic": simple, "forest": model}.items()}
print(scores)
json.dump(scores, open("metrics.json", "w"))
joblib.dump(model, "models/model.joblib")
joblib.dump(scaler, "models/scaler.joblib")
''',
}

# ---------------------------------------------------------------------- eta: planted faults

FILES["eta"] = {
"docs/goal.md": """# Delivery time at checkout

The app shows one number at checkout: "arrives within N minutes". We want 9 out of 10 orders
to arrive within the time shown. A late order gets a $5 credit, so late orders cost money and
trust. A time that is far too long loses the sale.
""",
"docs/model_card.md": """# Model card: delivery time

- **Predicts:** minutes from checkout to the door.
- **Model:** gradient-boosted trees, scikit-learn.
- **Data:** orders from March to October 2026. Trained up to 15 September, tested on later orders.
- **Accuracy:** mean absolute error of {train_mae} minutes on orders the model has not seen.
- **Used by:** the checkout page, through `src/serve.py`.
""",
"docs/columns.md": """# Columns of data/orders.csv

| Column | Meaning |
| --- | --- |
| order_id | Identifier |
| ordered_at | Local time of checkout |
| city | uptown, midtown, harbor |
| vehicle | bike, scooter, car |
| restaurant_id | The restaurant |
| distance_km | Restaurant to door, by road |
| items | Dishes in the order |
| kitchen_queue | Orders waiting in the kitchen at checkout, sent by the restaurant's tablet |
| minutes | Checkout to door |
""",
"src/features.py": '''"""Columns the model uses."""

NUMERIC = ["distance_km", "items", "kitchen_queue", "hour", "weekday", "restaurant_minutes"]
CATEGORICAL = ["city", "vehicle"]
FEATURES = NUMERIC + CATEGORICAL
''',
"src/train.py": '''"""Train the delivery time model.   python src/train.py"""

import json

import joblib
import pandas as pd
from features import CATEGORICAL, FEATURES
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

CUTOFF = "2026-09-16"

orders = pd.read_csv("data/orders.csv", parse_dates=["ordered_at"])
orders["hour"] = orders["ordered_at"].dt.hour
orders["weekday"] = orders["ordered_at"].dt.day_of_week
usual = orders.groupby("restaurant_id")["minutes"].mean()
orders["restaurant_minutes"] = orders["restaurant_id"].map(usual)

train = orders[orders["ordered_at"] < CUTOFF]
test = orders[orders["ordered_at"] >= CUTOFF]
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

model = make_pipeline(
    make_column_transformer((OneHotEncoder(sparse_output=False), CATEGORICAL),
                            remainder="passthrough"),
    HistGradientBoostingRegressor(max_iter=600, learning_rate=0.2, min_samples_leaf=5,
                                  random_state=0),
)
model.fit(train[FEATURES], train["minutes"])
metrics = {
    "train_mae": round(mean_absolute_error(train["minutes"], model.predict(train[FEATURES])), 1),
    "test_mae": round(mean_absolute_error(test["minutes"], model.predict(test[FEATURES])), 1),
}
print(metrics)
json.dump(metrics, open("metrics.json", "w"))
usual.to_json("models/restaurant_minutes.json")
joblib.dump(model, "models/model.joblib")
''',
"src/serve.py": '''"""The number the checkout page shows."""

import json
from datetime import datetime, timezone

import joblib
import pandas as pd
from features import FEATURES

model = joblib.load("models/model.joblib")
usual = json.load(open("models/restaurant_minutes.json"))
typical = sum(usual.values()) / len(usual)


def minutes_to_show(order: dict) -> int:
    now = datetime.now(timezone.utc)
    row = order | {
        "hour": now.hour,
        "weekday": now.weekday(),
        "restaurant_minutes": usual.get(str(order["restaurant_id"]), typical),
    }
    return round(float(model.predict(pd.DataFrame([row])[FEATURES])[0]))
''',
}

# --------------------------------------------------------------------- tickets: no planted fault

FILES["tickets"] = {
"docs/brief.md": """# Which support tickets will escalate?

A ticket escalates when the customer asks for a manager. Every hour the support lead gets the
newly opened tickets, ranked by the chance that they escalate **within 48 hours of being
opened**, and hands the top tenth to senior staff. The lead asked for a model that staff can
read, so between two equally good models we keep the simpler one.

The same business customers write to us again and again, and the model scores their next
tickets. We therefore test on later tickets and not on held-out customers.

A missed escalation costs about five times as much as a needless hand-over. Senior staff can
take one ticket in ten, so capacity sets the cut-off.
""",
"docs/columns.md": """# Columns

`data/tickets.csv`, one row per ticket. Owner: support operations.

| Column | Known when the ticket opens? | Meaning |
| --- | --- | --- |
| ticket_id, customer_id | yes | Identifiers, not used by the model |
| opened_at | yes | UTC |
| channel | yes | email, chat or phone |
| product | yes | billing, api or app |
| severity | yes | 1 to 4, chosen by the customer in the form and frozen when it is sent |
| seats | yes | Seats on the customer's plan |
| words | yes | Length of the first message, rounded to 10 |
| escalated_at | no | When a manager was asked for. Empty if never. Only used for the target |

Built in `src/features.py`: `earlier_escalations`, the customer's escalations in the 90 days
before this ticket was opened.
""",
"docs/model_card.md": """# Model card: ticket escalation

- **Target:** the ticket escalates within 48 hours of being opened.
- **Data:** tickets opened January to September 2026, with history from October 2025. Fitted on January to June. Model chosen on
  July and August. September was scored once, for the chosen model.
- **Model:** {chosen}. Validation ROC AUC: logistic regression {val_logistic}, boosted trees
  {val_boosted}. By the brief's rule, trees must win by 0.01 to be kept.
- **Test:** ROC AUC {test_auc} (95% range {test_low} to {test_high}). Always guessing the average
  scores 0.5.
- **Top tenth:** holds {caught} of the escalations.
- **Probabilities:** mean prediction {mean_pred}, actual rate {rate} on test.
- **Groups:** ROC AUC by product on test: {by_product}.
- **Not tested on:** customers' first tickets separately, or languages other than English.
- **Rollback:** the scorer reads the model version from its config. The last three are kept.
""",
"src/features.py": '''"""Target and features. Training and serving both import this file."""

import pandas as pd

CATEGORICAL = ["channel", "product"]
NUMERIC = ["severity", "seats", "words", "earlier_escalations"]
FEATURES = CATEGORICAL + NUMERIC
WINDOW = pd.Timedelta(hours=48)
HISTORY = pd.Timedelta(days=90)


def add_target(tickets):
    """Escalated within 48 hours. Drops tickets too recent to have a settled outcome."""
    settled = tickets["opened_at"] <= tickets["opened_at"].max() - WINDOW
    tickets = tickets[settled].copy()
    tickets["escalated"] = (tickets["escalated_at"] - tickets["opened_at"] <= WINDOW).astype(int)
    return tickets


def add_history(tickets, past):
    """Count each customer's escalations in the 90 days before the ticket opened."""
    events = past.loc[past["escalated_at"].notna(), ["customer_id", "escalated_at"]]
    pairs = tickets[["ticket_id", "customer_id", "opened_at"]].merge(events, on="customer_id")
    age = pairs["opened_at"] - pairs["escalated_at"]
    earlier = pairs[(age > pd.Timedelta(0)) & (age <= HISTORY)]
    counts = earlier.groupby("ticket_id").size()
    return tickets.assign(
        earlier_escalations=tickets["ticket_id"].map(counts).fillna(0).astype(int))


def check(tickets):
    """Stop on input the model was not built for."""
    assert tickets["ticket_id"].is_unique
    assert tickets["severity"].between(1, 4).all()
    assert tickets["channel"].isin(["email", "chat", "phone"]).all()
    assert tickets["product"].isin(["billing", "api", "app"]).all()
    assert (tickets["seats"] > 0).all() and (tickets["words"] >= 0).all()
''',
"src/train.py": '''"""Fit, choose, test once, save.   python src/train.py"""

import json

import joblib
import numpy as np
import pandas as pd
from features import CATEGORICAL, FEATURES, NUMERIC, add_history, add_target, check
from sklearn.compose import make_column_transformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

START, VALIDATION, TEST = "2026-01-01", "2026-07-01", "2026-09-01"
MIN_AUC = 0.70
SIMPLER_UNLESS = 0.01  # the trees must win by this much


def candidates():
    def columns():
        return make_column_transformer((OneHotEncoder(sparse_output=False), CATEGORICAL),
                                       (StandardScaler(), NUMERIC))
    return {
        "logistic": make_pipeline(columns(), LogisticRegression()),
        "boosted": make_pipeline(columns(), HistGradientBoostingClassifier(
            max_iter=80, learning_rate=0.05, max_leaf_nodes=8, random_state=0)),
    }


def auc(model, rows):
    return roc_auc_score(rows["escalated"], model.predict_proba(rows[FEATURES])[:, 1])


def main():
    raw = pd.read_csv("data/tickets.csv", parse_dates=["opened_at", "escalated_at"])
    check(raw)
    tickets = add_target(add_history(raw, raw))
    tickets = tickets[tickets["opened_at"] >= START]  # earlier ones lack 90 days of history
    fit = tickets[tickets["opened_at"] < VALIDATION]
    validation = tickets[tickets["opened_at"].between(VALIDATION, TEST, inclusive="left")]
    train = tickets[tickets["opened_at"] < TEST]
    test = tickets[tickets["opened_at"] >= TEST]

    fitted = {name: m.fit(fit[FEATURES], fit["escalated"]) for name, m in candidates().items()}
    val = {name: auc(m, validation) for name, m in fitted.items()}
    chosen = "boosted" if val["boosted"] - val["logistic"] > SIMPLER_UNLESS else "logistic"

    model = candidates()[chosen].fit(train[FEATURES], train["escalated"])
    p, y = model.predict_proba(test[FEATURES])[:, 1], test["escalated"].to_numpy()
    draws = np.random.default_rng(0).integers(0, len(y), (500, len(y)))
    low, high = np.quantile([roc_auc_score(y[d], p[d]) for d in draws], [0.025, 0.975])
    top = p >= np.quantile(p, 0.9)
    metrics = {
        "chosen": chosen, "val_logistic": round(val["logistic"], 3),
        "val_boosted": round(val["boosted"], 3), "test_auc": round(roc_auc_score(y, p), 3),
        "test_low": round(float(low), 3), "test_high": round(float(high), 3),
        "caught": f"{y[top].sum() / y.sum():.0%}", "mean_pred": round(float(p.mean()), 3),
        "rate": round(float(y.mean()), 3),
        "by_product": ", ".join(f"{k} {auc(model, g):.2f}" for k, g in test.groupby("product")),
    }
    print(metrics)
    if metrics["test_auc"] < MIN_AUC:
        raise SystemExit("Below the quality gate. Model not saved.")
    json.dump(metrics, open("metrics.json", "w"), indent=1)
    joblib.dump(model, "models/model.joblib")
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)


if __name__ == "__main__":
    main()
''',
"src/serve.py": '''"""Rank newly opened tickets. Uses the training feature code."""

import logging

import joblib
import numpy as np
from features import FEATURES, add_history, check

log = logging.getLogger("tickets")


def rank(new, past, path="models/model.joblib"):
    check(new)
    rows = add_history(new, past)
    p = joblib.load(path).predict_proba(rows[FEATURES])[:, 1]
    if not np.isfinite(p).all():
        raise ValueError("Non-finite score")
    log.info("scored %s", rows[["ticket_id", *FEATURES]].assign(p=p).to_json(orient="records"))
    return rows.assign(chance=p).sort_values("chance", ascending=False)
''',
"tests/test_features.py": '''import sys

import pandas as pd
import pytest

sys.path.insert(0, "src")
from features import add_history, add_target, check  # noqa: E402


def tickets():
    return pd.DataFrame({
        "ticket_id": [1, 2, 3, 4], "customer_id": [7, 7, 7, 8],
        "opened_at": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-10", "2026-02-01"]),
        "escalated_at": pd.to_datetime(["2026-01-02 12:00:00", None, "2026-01-13 00:00:00", None]),
        "channel": "email", "product": "api", "severity": 2, "seats": 5, "words": 40,
    })


def test_only_escalations_before_opening_count():
    assert add_history(tickets(), tickets())["earlier_escalations"].tolist() == [0, 0, 1, 0]


def test_target_is_48_hours_and_drops_unsettled():
    assert add_target(tickets())["escalated"].tolist() == [1, 0, 0]


def test_check_stops_bad_severity():
    with pytest.raises(AssertionError):
        check(tickets().assign(severity=9))
''',
".github/workflows/ci.yml": """name: ci
on: [pull_request]
permissions:
  contents: read
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: pip install -r requirements.txt pytest
      - run: pytest -q
""",
}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def readmit_data(rng):
    start, end = pd.Timestamp("2024-01-01"), pd.Timestamp("2026-06-30")
    stays, visits = [], []
    for patient in range(3400):
        frail, age = rng.normal(), int(np.clip(rng.normal(64, 15), 18, 97))
        distance, bmi = round(rng.gamma(2, 6), 1), rng.normal(27, 5)
        day = start + pd.Timedelta(days=int(rng.integers(0, 800)))
        while day <= end:
            los = 1 + int(rng.gamma(2, 2.6))
            diagnoses = 1 + rng.poisson(np.exp(1.1 + 0.3 * frail))
            medicines = rng.poisson(3 + 0.9 * diagnoses)
            out = day + pd.Timedelta(days=los)
            known = round(float(bmi + rng.normal(0, 0.6)), 1)
            stays.append((patient + 20000, day, out, age, distance, diagnoses, medicines,
                          999.0 if rng.random() < 0.11 else known))
            risk = sigmoid(-2.3 + 1.1 * frail + 0.11 * diagnoses + 0.05 * (los - 5)
                           + 0.012 * (age - 64) + 0.04 * (bmi - 27))
            back = rng.random() < risk
            if not back and rng.random() < 0.55:
                gap = 10_000
            else:
                gap = 1 + int(rng.integers(0, 30) if back else 30 + rng.exponential(200))
            for _ in range(rng.poisson(1.6)):
                after = int(rng.integers(1, 31))
                if after < gap:
                    visits.append((patient + 20000, out + pd.Timedelta(days=after)))
            day = out + pd.Timedelta(days=gap)
    stays = pd.DataFrame(stays, columns=["patient_id", "admit_date", "discharge_date", "age",
                                         "distance_km", "n_diagnoses", "n_medications", "bmi"])
    stays = stays[stays["discharge_date"] <= end].sort_values("admit_date")
    stays.insert(0, "stay_id", np.arange(len(stays)) + 500_000)
    return {"stays.csv": stays, "visits.csv": pd.DataFrame(visits, columns=["patient_id", "visit_date"])}


def eta_data(rng):
    n, shops = 9000, 1500
    seconds = np.sort(rng.integers(0, 244 * 86400, n))
    days = pd.Timestamp("2026-03-01") + pd.to_timedelta(seconds // 86400, unit="D")
    hour = rng.choice(np.arange(11, 23), n, p=np.array([5, 9, 8, 4, 3, 4, 9, 14, 16, 13, 9, 6]) / 100)
    at = days + pd.to_timedelta(hour * 3600 + rng.integers(0, 3600, n), unit="s")
    late = np.asarray(at >= pd.Timestamp("2026-08-20"))
    city = np.where(late & (rng.random(n) < 0.16), "harbor", rng.choice(["uptown", "midtown"], n))
    vehicle = rng.choice(["bike", "scooter", "car"], n, p=[0.45, 0.35, 0.2])
    shop = rng.integers(0, shops, n)
    slow = rng.normal(0, 3.5, shops)
    distance, items, queue = (rng.gamma(3, 1.0, n) + 0.3).round(1), 1 + rng.poisson(1.8, n), rng.poisson(4, n)
    minutes = (13 + 3.1 * distance + 1.0 * items + 1.3 * queue + slow[shop]
               + 5.5 * np.isin(hour, [18, 19, 20]) + 2.5 * (vehicle == "bike")
               + rng.normal(0, 5, n) + (city == "harbor") * rng.exponential(14, n))
    order = pd.DataFrame({
        "ordered_at": at, "city": city, "vehicle": vehicle, "restaurant_id": shop + 3000,
        "distance_km": distance, "items": items, "kitchen_queue": queue.astype(float),
        "minutes": minutes.clip(8).round(1)}).sort_values("ordered_at")
    lost = np.where(order["ordered_at"] >= "2026-09-20", 0.34, 0.01)
    order.loc[rng.random(n) < lost, "kitchen_queue"] = np.nan
    order.insert(0, "order_id", np.arange(n) + 700_000)
    return {"orders.csv": order}


def tickets_data(rng):
    n, customers = 14000, 1300
    at = pd.Timestamp("2025-10-01") + pd.to_timedelta(
        np.sort(rng.integers(0, 365 * 86400, n)), unit="s")
    who = rng.integers(0, customers, n)
    grumpy, seats = rng.normal(0, 0.8, customers), np.exp(rng.normal(3, 0.9, customers)).astype(int) + 1
    severity = rng.choice([1, 2, 3, 4], n, p=[0.35, 0.35, 0.2, 0.1])
    channel = rng.choice(["email", "chat", "phone"], n, p=[0.5, 0.3, 0.2])
    product = rng.choice(["billing", "api", "app"], n, p=[0.3, 0.3, 0.4])
    words = (np.exp(rng.normal(4.2, 0.6, n)) / 10).round() * 10
    p = sigmoid(-4.6 + 1.05 * severity + grumpy[who] + 0.5 * (channel == "phone")
                + 0.35 * (product == "billing") + 0.3 * np.log(seats[who] / 20) + 0.002 * (words - 70))
    soon = rng.random(n) < p
    later = ~soon & (rng.random(n) < 0.03)
    hours = np.where(soon, rng.uniform(0.5, 47.5, n), rng.uniform(49, 400, n))
    when = (at + pd.to_timedelta((hours * 3600).astype(int), unit="s")).where(soon | later)
    return {"tickets.csv": pd.DataFrame({
        "ticket_id": np.arange(n) + 900_000, "customer_id": who + 4000, "opened_at": at,
        "channel": channel, "product": product, "severity": severity, "seats": seats[who],
        "words": words.astype(int), "escalated_at": when})}


def main():
    import joblib
    import sklearn

    out = Path(sys.argv[1])
    pins = PINS.format(np.__version__, pd.__version__, sklearn.__version__, joblib.__version__)
    makers = {"readmit": readmit_data, "eta": eta_data, "tickets": tickets_data}
    for seed, (name, make) in enumerate(makers.items()):
        root = out / name
        for path, text in (FILES[name] | {"requirements.txt": pins, ".gitignore": "data/\nmodels/\n"}).items():
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text(text)
        for folder in ("data", "models"):
            (root / folder).mkdir(exist_ok=True)
        for file, table in make(np.random.default_rng(20 + seed)).items():
            table.to_csv(root / "data" / file, index=False)
        subprocess.run([sys.executable, "src/train.py"], cwd=root, check=True)
        card = root / "docs/model_card.md"
        if card.exists():
            card.write_text(card.read_text().format(**json.loads((root / "metrics.json").read_text())))


if __name__ == "__main__":
    main()
