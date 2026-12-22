"""A copied row is the same row, not another one that happens to have the same values."""

from __future__ import annotations

import pandas as pd
import pytest

from plumb import config
from plumb.audits import REGISTRY
from plumb.gatherers.data import DataGatherer


def gather(root, train, test, config_lines=""):
    train.to_csv(root / "train.csv", index=False)
    test.to_csv(root / "test.csv", index=False)
    (root / "plumb.toml").write_text(
        f'[data]\ntrain = "train.csv"\ntest = "test.csv"\nlabel = "y"\n{config_lines}\n')
    settings = config.load(root)
    ds = DataGatherer().gather(settings, {})
    assert ds is not None
    checks = {c: REGISTRY[c].run({"data": ds}, settings)
              for c in ("train-test-overlap", "duplicate-rows")}
    return ds, checks


def rows(ids, months, x=1.0):
    return pd.DataFrame({"person": ids, "month": months, "x": x,
                         "y": [i % 2 for i in ids]})


JAN, FEB = "2026-01-01", "2026-02-01"
WHO, WHEN = 'id_columns = ["person"]', 'time_column = "month"'


def test_different_people_with_the_same_values_are_not_copies(tmp_path):
    ds, checks = gather(tmp_path, rows([1, 2, 3], JAN), rows([4, 5], JAN), WHO)
    assert (ds.overlap["rows"], ds.overlap["look_alikes"], ds.duplicates["rows"]) == (0, 2, 0)
    assert checks["train-test-overlap"].score == checks["duplicate-rows"].score == 1.0
    assert "2 more have the same feature values" in checks["train-test-overlap"].display


def test_one_person_in_two_months_is_not_a_copy(tmp_path):
    ds, _ = gather(tmp_path, rows([1, 1, 2], [JAN, FEB, JAN]), rows([1, 2], ["2026-03-01"] * 2),
                   f"{WHO}\n{WHEN}")
    assert ds.overlap["identity"] == ["person", "month"]
    assert (ds.overlap["rows"], ds.duplicates["rows"]) == (0, 0)


def test_the_grain_can_be_several_columns(tmp_path):
    ds, _ = gather(tmp_path, rows([1, 2], [JAN, JAN]), rows([1, 1], [JAN, FEB]),
                   'id_columns = ["person", "month"]')
    assert ds.features == ["x"]
    assert (ds.overlap["rows"], ds.overlap["look_alikes"]) == (1, 1)


@pytest.mark.parametrize("lines", [WHO, f"{WHO}\n{WHEN}"])
def test_a_real_copy_is_still_caught(tmp_path, lines):
    train = rows([1, 2, 2], [JAN, "2026-01-02 09:30:00", "2026-01-02 09:30:00"])
    # Dates only in test: the same moment must match however the column is written.
    ds, checks = gather(tmp_path, train, rows([1, 9], [JAN, JAN]), lines)
    assert (ds.overlap["rows"], ds.duplicates["rows"]) == (1, 1)
    assert checks["train-test-overlap"].score == 0.0
    assert not checks["train-test-overlap"].warnings


def test_without_identifiers_a_match_may_be_a_coincidence(tmp_path):
    ds, checks = gather(tmp_path, rows([1, 3], JAN), rows([5], JAN), 'features = ["x"]')
    assert ds.overlap["rows"] == 1 and ds.overlap["look_alikes"] == 0
    for c in checks.values():
        assert "id_columns" in c.warnings[0]


def test_an_id_column_missing_from_one_file_is_reported(tmp_path):
    ds, _ = gather(tmp_path, rows([1], JAN), rows([1], JAN).drop(columns="person"), WHO)
    assert ds.overlap["identity"] == [] and "['person']" in ds.warnings[-1]
