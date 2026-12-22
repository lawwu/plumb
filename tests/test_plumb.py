from __future__ import annotations

import json
import textwrap
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from plumb import budget, config, rubric, runner, scoring
from plumb.cli import main
from plumb.gatherers import data as D
from plumb.gatherers.code import CodeGatherer
from plumb.gatherers.repo import RepoGatherer

# ---------------------------------------------------------------- rubric


def test_rubric_has_28_tests_seven_per_section():
    assert [len(v) for v in rubric.MLTS.values()] == [7, 7, 7, 7]


@pytest.mark.parametrize("score,label", [(0, "0"), (0.5, "(0,1]"), (1, "(0,1]"), (1.5, "(1,2]"),
                                         (3, "(2,3]"), (5, "(3,5]"), (5.5, ">5")])
def test_band_labels_follow_table_v(score, label):
    assert rubric.band_label(score) == label


def test_band_text_at_boundaries():
    assert rubric.band(0).startswith("Still research")
    assert rubric.band(1).startswith("Some testing")
    assert rubric.band(6).startswith("Outstanding")


# --------------------------------------------------------------- scoring


def _practice_audits(points: dict[str, list[float]]) -> dict:
    audits = {}
    for sec, pts in points.items():
        for n, p in enumerate(pts, 1):
            level = {0: "none", 0.5: "manual", 1: "automated"}[p]
            audits[rubric.mlts_id(sec, n)] = {"score": p, "scoreDisplayMode": "numeric",
                                              "level": level}
    return audits


def test_ml_test_score_is_minimum_of_section_sums():
    audits = _practice_audits({"data": [1] * 7, "model": [0.5] * 7,
                               "infra": [1, 1, 0, 0, 0, 0, 0], "monitor": [1] * 4 + [0] * 3})
    m = scoring.ml_test_score(audits)
    assert m["sections"]["model"]["points"] == 3.5
    assert m["score"] == 2.0 and m["weakest"] == ["infra"]


def test_category_score_skips_unscored_and_zero_weight():
    cat = {"auditRefs": [{"id": "a", "weight": 3}, {"id": "b", "weight": 1},
                         {"id": "c", "weight": 1}, {"id": "d", "weight": 0}]}
    audits = {"a": {"score": 1.0, "scoreDisplayMode": "binary"},
              "b": {"score": 0.0, "scoreDisplayMode": "binary"},
              "c": {"score": None, "scoreDisplayMode": "notApplicable"},
              "d": {"score": 0.0, "scoreDisplayMode": "binary"}}
    assert scoring.category_score(cat, audits) == 0.75


# ------------------------------------------------------------ code / leaks


def _repo(tmp_path: Path, files: dict[str, str]):
    for name, text in files.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(textwrap.dedent(text))
    s = config.load(tmp_path)
    art = {"repo": RepoGatherer().gather(s, {})}
    art["code"] = CodeGatherer().gather(s, art)
    return art


def test_detects_scaler_fit_before_split(tmp_path):
    art = _repo(tmp_path, {"train.py": """
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
        a, b = train_test_split(X)
    """})
    hits = art["code"].pre_split_fits
    assert len(hits) == 1 and hits[0].preprocessor == "StandardScaler"


def test_fit_after_split_is_clean(tmp_path):
    art = _repo(tmp_path, {"train.py": """
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import train_test_split
        def main(X):
            a, b = train_test_split(X)
            StandardScaler().fit(a)
    """})
    assert art["code"].pre_split_fits == []


def test_notebook_cells_are_parsed(tmp_path):
    nb = {"cells": [{"cell_type": "code", "source": ["%matplotlib inline\n", "import optuna\n"]}],
          "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    art = _repo(tmp_path, {"nb.ipynb": json.dumps(nb)})
    assert "optuna" in art["code"].modules["nb.ipynb"].imports


# ------------------------------------------------------------------- data


def test_row_overlap_ignores_dtype_differences():
    a = pd.DataFrame({"x": [1, 2, 3], "c": ["a", "b", "c"]})
    b = pd.DataFrame({"x": [1.0, 9.0], "c": ["a", "z"]})
    assert D.row_overlap(a, b, ["x", "c"]) == {"rows": 1, "share": 0.5}


def test_single_feature_leak_is_found():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    df = pd.DataFrame({"leak": y + rng.normal(0, 0.01, 2000), "noise": rng.normal(size=2000),
                       "y": y})
    scores = D.single_feature_scores(df[:1500], df[1500:], ["leak", "noise"], "y",
                                     "classification")
    assert scores[0]["feature"] == "leak" and scores[0]["score"] > 0.99
    assert scores[1]["score"] < 0.6


def test_schema_conformance_flags_unseen_categories_and_range():
    train = pd.DataFrame({"x": [0.0, 1.0], "c": ["a", "b"]})
    test = pd.DataFrame({"x": [0.5, 5.0], "c": ["a", "q"]})
    rows = D.conformance(D.infer_schema(train, ["x", "c"]), test)
    assert {r["column"] for r in rows} == {"x", "c"}


# ----------------------------------------------------------------- budget


def test_budget_errors_and_warnings():
    b = config.Budget(min={"ml_test_score": 1.0, "health": 0.5},
                      audits={"a": "error", "b": "warn"})
    lhr = {"mlTestScore": {"score": 0.5}, "categories": {"health": {"score": 0.9}},
           "audits": {"a": {"score": 1.0, "scoreDisplayMode": "binary", "displayValue": ""},
                      "b": {"score": 0.0, "scoreDisplayMode": "binary", "displayValue": ""}}}
    r = budget.evaluate(b, lhr)
    assert not r["passed"] and r["failed"] == 1 and r["warned"] == 1


def test_unknown_tolerance_is_rejected(tmp_path):
    (tmp_path / "plumb.toml").write_text("[budget.tolerances]\nfeature_dorp = 0.1\n")
    with pytest.raises(ValueError, match="feature_dorp"):
        config.load(tmp_path)


# ------------------------------------------------------------- end to end


@pytest.fixture
def project(tmp_path: Path) -> Path:
    rng = np.random.default_rng(1)
    n = 1600
    df = pd.DataFrame({
        "when": pd.date_range("2025-01-01", periods=n, freq="h"),
        "signal": rng.normal(size=n),
        "signal2": rng.normal(size=n),
        "noise1": rng.normal(size=n),
        "noise2": rng.normal(size=n),
        "group": rng.choice(["a", "b"], n),
    })
    df["y"] = (df["signal"] + 0.7 * df["signal2"] + rng.normal(0, 0.8, n) > 0).astype(int)
    (tmp_path / "data").mkdir()
    df[:1200].to_csv(tmp_path / "data/train.csv", index=False)
    df[1200:].to_csv(tmp_path / "data/test.csv", index=False)
    feats = ["signal", "signal2", "noise1", "noise2"]
    model = LogisticRegression().fit(df[:1200][feats], df[:1200]["y"])
    joblib.dump(model, tmp_path / "model.joblib")
    (tmp_path / "train.py").write_text("import random\nrandom.seed(0)\n")
    (tmp_path / "plumb.toml").write_text(textwrap.dedent("""
        [data]
        train = "data/train.csv"
        test = "data/test.csv"
        label = "y"
        time_column = "when"
        features = ["signal", "signal2", "noise1", "noise2"]
        slices = ["group"]

        [model]
        path = "model.joblib"

        [attest]
        "mlts-infra-6" = { level = "n/a", reason = "batch only" }

        [budget]
        min = { ml_test_score = 0.5 }
        audits = { "temporal-split" = "error", "single-feature-leakage" = "error" }
        tolerances = { feature_drop = 0.01 }
    """))
    return tmp_path


def test_end_to_end_report(project):
    lhr = runner.run(config.load(project))
    a = lhr["audits"]
    assert lhr["runWarnings"] == []
    assert not [k for k, v in a.items() if v["scoreDisplayMode"] == "error"]
    assert a["temporal-split"]["score"] == 1.0
    assert a["train-test-overlap"]["score"] == 1.0
    assert a["training-reproducible"]["score"] == 1.0
    assert a["feature-minimization"]["scoreDisplayMode"] == "numeric"
    assert a["mlts-infra-1"]["level"] == "manual"  # seed + plumb's re-run, no lockfile/CI
    assert a["mlts-infra-6"]["scoreDisplayMode"] == "notApplicable"
    assert lhr["budget"]["passed"]


def test_feature_minimization_drops_noise_keeps_signal(project):
    from plumb.gatherers.data import DataGatherer
    from plumb.gatherers.model import ModelGatherer

    s = config.load(project)
    art = {"data": DataGatherer().gather(s, {})}
    ev = ModelGatherer().gather(s, art)
    assert ev is not None and ev.minimization is not None
    mz = ev.minimization
    assert set(mz["keep"]) >= {"signal", "signal2"}
    assert set(mz["removable"]) <= {"noise1", "noise2"}
    assert mz["removable"], "pure-noise features should be removable"


def test_cli_writes_reports_and_exit_code(project, capsys):
    assert main(["audit", str(project), "-q"]) == 0
    out = project / ".plumb"
    assert (out / "report.html").read_text().startswith("<!DOCTYPE html>")
    assert json.loads((out / "report.json").read_text())["mlTestScore"]["score"] >= 0.5
    (project / "plumb.toml").write_text(
        (project / "plumb.toml").read_text().replace("ml_test_score = 0.5", "ml_test_score = 6"))
    assert main(["audit", str(project), "-q", "--format", "json"]) == 1


def test_static_only_audit_without_config(tmp_path):
    (tmp_path / "x.py").write_text("print(1)\n")
    lhr = runner.run(config.load(tmp_path))
    assert lhr["audits"]["train-test-overlap"]["scoreDisplayMode"] == "notApplicable"
    assert lhr["mlTestScore"]["score"] == 0


# ------------------------------------------------------------ text columns

TEXT_DTYPES = ["object", "str", "string", "category"]


@pytest.mark.parametrize("dtype", TEXT_DTYPES)
def test_text_labels_are_classification(dtype):
    assert D.infer_task(pd.Series(["yes", "no"] * 20, dtype=dtype)) == "classification"


@pytest.mark.parametrize("values,task", [
    ([True, False] * 20, "classification"), ([0, 1] * 20, "classification"),
    (np.linspace(0, 1, 40), "regression"), (range(40), "regression")])
def test_other_labels_keep_their_task(values, task):
    assert D.infer_task(pd.Series(values)) == task


@pytest.mark.parametrize("dtype", TEXT_DTYPES)
def test_emails_are_found_by_value_in_any_text_dtype(dtype):
    df = pd.DataFrame({"contact": pd.Series([f"u{i}@example.com" for i in range(50)], dtype=dtype),
                       "plan": pd.Series(["basic", "pro"] * 25, dtype=dtype), "n": range(50)})
    assert [h["column"] for h in D.pii_columns(df, list(df))] == ["contact"]


def test_a_project_with_text_labels_audits_as_classification(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=600), "z": rng.normal(size=600)})
    df["contact"] = [f"u{i}@example.com" for i in range(600)]
    df["y"] = np.where(df.x + rng.normal(size=600) > 0, "yes", "no")
    df[:400].to_csv(tmp_path / "train.csv", index=False)
    df[400:].to_csv(tmp_path / "test.csv", index=False)
    model = LogisticRegression().fit(df.loc[:399, ["x", "z"]], df.loc[:399, "y"])
    joblib.dump(model, tmp_path / "m.joblib")
    (tmp_path / "plumb.toml").write_text(
        '[data]\ntrain = "train.csv"\ntest = "test.csv"\nlabel = "y"\nid_columns = ["contact"]\n'
        '[model]\npath = "m.joblib"\n')
    lhr = runner.run(config.load(tmp_path))
    assert lhr["environment"]["task"] == "classification"
    assert lhr["environment"]["metric"] == "roc_auc"
    assert "contact" in lhr["audits"]["pii-columns"]["displayValue"]
    errors = {k: a["explanation"] for k, a in lhr["audits"].items()
              if a["scoreDisplayMode"] == "error"}
    assert not errors
    assert "AUC" in str(lhr["audits"]["single-feature-leakage"]["details"])
