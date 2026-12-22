import pandas as pd
import pytest

from churn.features import FEATURES, select


def test_select_keeps_feature_order():
    df = pd.DataFrame({c: [0] for c in reversed(FEATURES)} | {"extra": [1]})
    assert list(select(df).columns) == FEATURES


def test_select_rejects_missing_columns():
    with pytest.raises(KeyError):
        select(pd.DataFrame({"tenure_months": [1]}))
