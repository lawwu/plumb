import pandas as pd
import pandera as pa
import pytest

from churn.schema import SCHEMA


def test_schema_rejects_negative_tenure():
    bad = pd.DataFrame({"tenure_months": [-1], "monthly_charges": [50.0],
                        "support_tickets": [0], "last_login_days": [1.0],
                        "contract": ["month"], "plan": ["basic"], "region": ["north"],
                        "payment_method": ["card"]})
    with pytest.raises(pa.errors.SchemaError):
        SCHEMA.validate(bad)
