"""Reading one column at a time must give what reading the whole file gives."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from plumb import config
from plumb.gatherers import data as D

N = 100


@pytest.fixture(autouse=True)
def small_chunks(monkeypatch):
    monkeypatch.setattr(D, "CSV_CHUNK", 30)


def frame() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    late = np.arange(N) >= 60  # so the first chunks look different from the last ones
    return pd.DataFrame({
        "x": rng.normal(size=N),
        "whole then decimal": ["2.5" if on else "2" for on in late],
        "codes": ["A12" if on else "007" for on in late],
        "number then flag": ["True" if on else "1" for on in late],
        "text late": ["z" if on else None for on in late],
        "number late": [4 if on else None for on in late],
        "gap late": [None if i == 70 else i for i in range(N)],
        "flag": rng.random(N) < 0.5,
        "flag with gap": [None if i == 70 else i % 2 == 0 for i in range(N)],
        "text": rng.choice(["a", "NA", "None", 'q"t', "é, x"], N),
        "empty": [None] * N,
        "day": pd.date_range("2025-01-01", periods=N).strftime("%Y-%m-%d"),
    })


@pytest.mark.parametrize("name", ["d.csv", "d.csv.gz", "d.tsv"])
def test_csv_columns_match_a_full_read(tmp_path, name):
    path = tmp_path / name
    frame().to_csv(path, index=False, sep="\t" if name.endswith("tsv") else ",")
    full, table = D.read_table(path), D.Table(path, tmp_path)
    assert (table.columns, len(table)) == (list(full.columns), N)
    assert len(list(tmp_path.glob("part-*"))) == 4
    for c in full:
        pd.testing.assert_series_equal(table[c], full[c], check_exact=True)
    assert table["codes"][0] == "007"


@pytest.mark.parametrize("suffix", ["parquet", "feather"])
def test_binary_columns_match_a_full_read(tmp_path, suffix):
    df = frame().assign(cat=lambda d: d["text"].astype("category"),
                        whole=lambda d: d["gap late"].astype("Int64"),
                        day=lambda d: pd.to_datetime(d["day"]),
                        date=lambda d: d["day"].dt.date)
    path = tmp_path / f"d.{suffix}"
    getattr(df, f"to_{suffix}")(path)
    full, table = D.read_table(path), D.Table(path, tmp_path)
    for c in full:
        pd.testing.assert_series_equal(table[c], full[c], check_exact=True)


def test_a_saved_index_is_not_a_column(tmp_path):
    frame().set_index("day").to_parquet(tmp_path / "d.parquet")
    table = D.Table(tmp_path / "d.parquet", tmp_path)
    assert "day" not in table and list(table["x"].index) == list(range(N))


def test_a_header_only_csv_has_no_rows(tmp_path):
    (tmp_path / "d.csv").write_text("a,b\n")
    table = D.Table(tmp_path / "d.csv", tmp_path)
    assert (table.columns, len(table), len(table["a"])) == (["a", "b"], 0, 0)


@pytest.mark.parametrize("rows", [50, 400])
def test_the_sample_is_the_one_pandas_draws(rows):
    df = pd.DataFrame({"x": range(rows)})
    want = df.sample(n=100, random_state=0) if rows > 100 else df
    assert list(D._sample_rows(rows, 100)) == list(want.index)


def test_row_hashes_ignore_types_but_not_large_ids():
    same = [pd.Series([1, 2]), pd.Series([1.0, 2.0]), pd.Series([1, 2], dtype="Int64")]
    first, *rest = [D._row_hashes(pd.DataFrame({"x": s}), ["x"]).tolist() for s in same]
    assert all(r == first for r in rest)
    zeros = D._row_hashes(pd.DataFrame({"x": [0.0, -0.0]}), ["x"])
    assert zeros[0] == zeros[1]
    ids = pd.DataFrame({"x": [2**60, 2**60 + 1]})  # equal as float64
    assert D._repeats(D._row_hashes(ids, ["x"])) == 0


def test_every_row_counts_even_past_the_sample(tmp_path):
    """max_rows limits what the models see, not the whole-table checks."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300), "same": 1, "id": [f"u{i}" for i in range(300)],
                       "y": rng.integers(0, 2, 300)})
    train = pd.concat([df[:200], df[:10]])
    test = pd.concat([df[200:], df[:5]])
    train.to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    (tmp_path / "plumb.toml").write_text(
        '[data]\ntrain = "train.csv"\ntest = "test.csv"\nlabel = "y"\n[model]\nmax_rows = 40\n')
    ds = D.DataGatherer().gather(config.load(tmp_path), {})
    assert ds is not None
    assert (len(ds.train), ds.n_rows) == (40, {"train": 210, "test": 105})
    assert (ds.duplicates["rows"], ds.overlap["rows"]) == (10, 5)
    assert (ds.constant, ds.id_like) == (["same"], ["id"])
