"""Online scoring endpoint. Reuses the training feature code (Rule #32)."""

import logging

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI

from churn.features import select
from churn.schema import SCHEMA

log = logging.getLogger("churn.serve")
app = FastAPI()
model = joblib.load("models/model.joblib")


@app.post("/score")
def score(payload: dict) -> dict:
    df = SCHEMA.validate(pd.DataFrame([payload]))
    log.info("serving features: %s", payload)  # Rule #29: log what we served on
    p = float(model.predict_proba(select(df))[0, 1])
    if not np.isfinite(p):
        raise ValueError("non-finite score")
    return {"churn_probability": p}
