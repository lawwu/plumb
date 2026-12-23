"""Input schema, validated in tests and at the serving boundary."""

import pandera as pa

# JSON has one number type, so a caller may send 15 for 15.0: float columns are converted.
SCHEMA = pa.DataFrameSchema({
    "tenure_months": pa.Column(int, pa.Check.in_range(0, 120)),
    "monthly_charges": pa.Column(float, pa.Check.in_range(0, 500), coerce=True),
    "support_tickets": pa.Column(int, pa.Check.ge(0)),
    "last_login_days": pa.Column(float, pa.Check.ge(0), coerce=True),
    "contract": pa.Column(str, pa.Check.isin(["month", "one_year", "two_year"])),
    "plan": pa.Column(str, pa.Check.isin(["basic", "plus", "pro"])),
    "region": pa.Column(str),
    "payment_method": pa.Column(str),
})
