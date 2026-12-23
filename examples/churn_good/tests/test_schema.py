import pandas as pd
import pandera as pa
import pytest

from churn.schema import SCHEMA

ROW = {"tenure_months": 12, "monthly_charges": 50.0, "support_tickets": 0,
       "last_login_days": 1.0, "contract": "month", "plan": "basic", "region": "north",
       "payment_method": "card"}


def test_schema_rejects_negative_tenure():
    with pytest.raises(pa.errors.SchemaError):
        SCHEMA.validate(pd.DataFrame([ROW | {"tenure_months": -1}]))


def test_schema_accepts_whole_numbers_in_float_columns():
    out = SCHEMA.validate(pd.DataFrame([ROW | {"monthly_charges": 50, "last_login_days": 15}]))
    assert out["monthly_charges"].tolist() == [50.0]
    assert out["last_login_days"].dtype == float


@pytest.mark.parametrize("value", [-1, None, "soon"])
def test_schema_still_rejects_bad_login_days(value):
    with pytest.raises(pa.errors.SchemaError):
        SCHEMA.validate(pd.DataFrame([ROW | {"last_login_days": value}]))
