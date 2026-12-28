"""Checks on how a model fits and was set up: each finds its problem, and stays quiet without it."""

from __future__ import annotations

import json
import re

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from plumb import adapters, config, rubric
from plumb.audits import REGISTRY
from plumb.categories import CATEGORIES
from plumb.cli import main
from plumb.gatherers import fitting
from plumb.gatherers.data import DataGatherer
from plumb.gatherers.model import METRICS, Metric, ModelGatherer

HERE = re.compile(r"MLR\d{3}")


def found(got):
    assert got is not None
    return got


def table(n=1200, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: rng.normal(size=n) for c in ("a", "b", "c", "d")})
    df["y"] = (df.a + df.b + df.c + rng.normal(0, 1, n) > 0).astype(int)
    return df


def check(tmp_path, name: str, model, df: pd.DataFrame, extra: str = "", refit=False,
          features=None, budget: str = ""):
    """Run one check on a model fitted to the first three quarters of ``df``."""
    cut = len(df) * 3 // 4
    features = features or [c for c in df.columns if c != "y"]
    df[:cut].to_csv(tmp_path / "train.csv", index=False)
    df[cut:].to_csv(tmp_path / "test.csv", index=False)
    joblib.dump(model.fit(df[:cut][features], df[:cut]["y"]), tmp_path / "m.joblib")
    others = [c for c in REGISTRY if c in rubric.CODES and c != name]
    (tmp_path / "plumb.toml").write_text(
        f'[data]\ntrain = "train.csv"\ntest = "test.csv"\nlabel = "y"\nfeatures = {features}\n'
        f'[checks]\nignore = {json.dumps(others)}\n[budget.tolerances]\n{budget}\n'
        f'[model]\npath = "m.joblib"\nrefit = {str(refit).lower()}\n{extra}\n')
    s = config.load(tmp_path)
    art = {"data": DataGatherer().gather(s, {})}
    art["model"] = ModelGatherer().gather(s, art)
    p = REGISTRY[name].execute(art, s)
    assert p.mode != "error", p.explanation
    return p


def test_overfitting(tmp_path):
    assert check(tmp_path, "overfitting", DecisionTreeClassifier(random_state=0),
                 table()).score == 0
    assert check(tmp_path, "overfitting", LogisticRegression(), table()).score == 1


def test_an_error_in_any_units_is_compared_as_a_share():
    small, r2 = Metric("rmse", *METRICS["rmse"]), Metric("r2", *METRICS["r2"])
    assert fitting.needed(small, -0.001, 0.1, 0.03) == pytest.approx(0.0001)
    assert fitting.needed(r2, 0.001, 0.1, 0.03) == 0.03


def test_underfitting(tmp_path):
    df = table()
    assert check(tmp_path, "underfitting", DummyClassifier(), df).score == 0
    assert check(tmp_path, "underfitting", LogisticRegression(), df).score == 1


def test_underfitting_is_not_blamed_on_a_model_that_only_fails_on_test(tmp_path):
    df = table()
    df["y"] = np.random.default_rng(1).integers(0, 2, len(df))
    assert check(tmp_path, "underfitting", DecisionTreeClassifier(random_state=0), df).score == 1


def test_strong_baseline_finds_what_a_linear_model_misses(tmp_path):
    df = table(2000)
    df["kind"] = np.random.default_rng(2).choice(["u", "v"], len(df))
    df["y"] = (df.a * np.where(df.kind == "u", 1, -1) > 0).astype(int)
    pre = ColumnTransformer([("k", OneHotEncoder(), ["kind"])], remainder="passthrough")
    assert check(tmp_path, "strong-baseline", make_pipeline(pre, LogisticRegression()),
                 df).score == 0
    assert check(tmp_path, "strong-baseline", LogisticRegression(), table()).score == 1


@pytest.mark.parametrize("values", [["x", None, "y"], [f"v{i}" for i in range(400)]])
def test_strong_baseline_takes_missing_and_many_categories(values):
    X = pd.DataFrame({"n": np.arange(1200.0), "t": (values * 400)[:1200]})
    y = np.arange(1200) % 2
    fitting.strong_model("classification", X).fit(X, y).predict(
        pd.DataFrame({"n": [1.0], "t": ["never seen"]}))



@pytest.mark.parametrize(("yours", "gain", "score"), [
    (3.0, 0.0, 0.0), (3.0, 0.3, 1.0), (0.5, 0.0, 1.0)])
def test_slow_needs_a_real_wait_and_no_gain(tmp_path, monkeypatch, yours, gain, score):
    real = ModelGatherer.gather

    def gather(self, s, art):
        ev = found(real(self, s, art))
        ev.speed = {"seconds": {"predict": yours, "linear predict": 0.01}, "gain": gain,
                    "margin": 0.01}
        return ev
    monkeypatch.setattr(ModelGatherer, "gather", gather)
    assert check(tmp_path, "slower-than-baseline", LogisticRegression(), table(400)).score == score


def test_both_models_are_timed(tmp_path):
    p = check(tmp_path, "slower-than-baseline", LogisticRegression(), table(400), refit=True)
    assert p.score == 1 and "train" in p.display and "predict" in p.display


AUC = Metric("roc_auc", *METRICS["roc_auc"])


def folds_of(df, order=None, unit=None):
    order = pd.Series(range(len(df))) if order is None else order
    return found(fitting.folds(AUC, LogisticRegression(), df[["a", "b", "c", "d"]], df["y"], None,
                               order, unit, 2))["folds"]


def test_a_run_of_rows_unlike_the_others_is_named(tmp_path):
    df = table(2000)
    df.loc[900:1199, "y"] = np.random.default_rng(5).integers(0, 2, 300)  # part 4 of train
    p = check(tmp_path, "uneven-folds", LogisticRegression(), df, refit=True)
    assert p.score == 0
    assert [r["where"] for r in p.details["items"] if r["flag"]] == ["rows 901 to 1200"]


def test_parts_go_by_time_and_keep_units_whole():
    df = table(1000)
    late = pd.Series(range(1000))[::-1].reset_index(drop=True)
    assert folds_of(df, order=late)[0]["last"] == "199"
    unit = np.arange(1000) // 7
    block = fitting.blocks(late, unit)
    assert pd.Series(block).groupby(unit).nunique().max() == 1
    assert set(block) == set(range(5))


def test_steady_data_seldom_looks_uneven():
    flagged = sum(any(f["uneven"] for f in folds_of(table(500, seed))) for seed in range(20))
    assert flagged <= 3


def test_too_few_rows_of_a_class_for_folds():
    df = table(300)
    order = pd.Series(range(300))
    for y in (order < 12, order % 40 == 0):  # sorted by label; two of a class in each part
        assert fitting.folds(AUC, LogisticRegression(), df[["a"]], y.astype(int), None, order,
                             None, 1) is None


def test_dominant_feature(tmp_path):
    df = table()
    assert check(tmp_path, "dominant-feature", LogisticRegression(), df).score == 1
    df["y"] = (df.a + np.random.default_rng(3).normal(0, 1, len(df)) > 0).astype(int)
    p = check(tmp_path, "dominant-feature", LogisticRegression(), df)
    assert p.score == 0 and [r["feature"] for r in p.details["items"]] == ["a"]


@pytest.mark.parametrize(("metric", "score"), [("accuracy", 0), ("balanced_accuracy", 1)])
def test_rare_classes_matter_when_accuracy_is_the_metric(tmp_path, metric, score):
    df = table()
    df["y"] = (df.a > 1.3).astype(int)
    assert check(tmp_path, "rare-classes", LogisticRegression(), df,
                 f'metric = "{metric}"').score == score


def test_rare_depends_on_the_number_of_classes():
    y = pd.Series([0] * 50 + [1] * 35 + [2] * 15)
    assert next(iter(fitting.class_shares(y, None).items())) == ("2", 0.15)
    assert next(iter(fitting.class_shares(y, np.r_[np.ones(85), np.full(15, 10.0)]))) == "1"


def searched(estimator, grid):
    df = table(300)
    return found(fitting.search(GridSearchCV(estimator, grid, cv=2).fit(df[["a", "b"]], df["y"])))


def test_search_edge(tmp_path):
    df = table(600)
    df["y"] = (df.a + df.b > 0).astype(int)
    wide = GridSearchCV(LinearSVC(), {"C": [1e-7, 1e-1]}, cv=2)
    p = check(tmp_path, "search-edge", wide, df)
    assert p.score == 0 and p.details["items"][0]["side"] == "highest"
    # Inside a Pipeline, and the other way round.
    inner = make_pipeline(StandardScaler(), LinearSVC())
    grid = {"linearsvc__C": [1e-7, 1e-1]}
    assert check(tmp_path, "search-edge", GridSearchCV(inner, grid, cv=2), df).score == 0
    assert check(tmp_path, "search-edge", make_pipeline(StandardScaler(), wide), df).score == 0
    assert check(tmp_path, "search-edge", LogisticRegression(), df).mode == "notApplicable"


def test_an_edge_that_cannot_move_is_not_one():
    # max_features as a share can't be more than 1; words and True/False have no edge.
    got = searched(DecisionTreeClassifier(random_state=0, max_depth=3),
                   {"max_features": [0.01, 1.0]})
    assert got["edges"] == []
    assert searched(LogisticRegression(), {"fit_intercept": [True, False]})["edges"] == []


def test_a_random_search_without_refit_is_read():
    df = table(300)
    s = RandomizedSearchCV(DecisionTreeClassifier(), {"max_depth": [2, 3, 4]}, n_iter=3, cv=2,
                           refit=False).fit(df[["a", "b"]], df["y"])
    assert found(fitting.search(s))["gaps"] == []


def test_search_gaps():
    got = searched(HistGradientBoostingClassifier(max_iter=5), {"max_depth": [2, 3]})
    assert got["gaps"] == [{"model": "HistGradientBoostingClassifier",
                            "settings": ["learning_rate"]}]
    pipe = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=5))
    got = searched(pipe, {"randomforestclassifier__min_samples_leaf": [1, 5]})
    assert got["gaps"] == [{"model": "RandomForestClassifier", "settings": ["max_features"]}]


@pytest.mark.parametrize(("model", "untuned"), [
    (RandomForestClassifier(random_state=1, n_jobs=2, class_weight="balanced"), 1),
    (RandomForestClassifier(max_depth=4), 0),
    (make_pipeline(StandardScaler(), LinearSVC(C=0.5)), 0),
    (make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)), 1)])
def test_default_settings(model, untuned):
    assert len(found(fitting.defaults(model))["untuned"]) == untuned


def test_default_settings_of_boosters():
    xgb, lgb = pytest.importorskip("xgboost"), pytest.importorskip("lightgbm")
    assert found(fitting.defaults(xgb.XGBClassifier()))["untuned"]
    assert not found(fitting.defaults(xgb.XGBClassifier(max_depth=3)))["untuned"]
    assert found(fitting.defaults(lgb.LGBMRegressor(verbose=-1)))["untuned"]
    booster = xgb.train({"objective": "binary:logistic"}, xgb.DMatrix([[0.0], [1.0]], [0, 1]), 1)
    assert fitting.defaults(adapters.wrap_booster(booster)) is None


def test_correlated_features(tmp_path):
    df = table()
    assert check(tmp_path, "correlated-features", LogisticRegression(), df).score == 1
    df["e"] = -np.exp(df.a)  # not a straight line, and downwards
    df.loc[::50, "e"] = 0.0
    p = check(tmp_path, "correlated-features", LogisticRegression(), df)
    assert p.score == 0 and {p.details["items"][0][k] for k in "ab"} == {"a", "e"}


def test_coefficient_scale(tmp_path):
    df = table()
    df["b"] *= 1000
    df["kind"] = np.where(df.a > 2, "u", "v")  # a rare one-hot column isn't a scale problem
    text = ("k", OneHotEncoder(), ["kind"])
    raw = make_pipeline(ColumnTransformer([text], remainder="passthrough"),
                        LogisticRegression(max_iter=5000))
    p = check(tmp_path, "coefficient-scale", raw, df)
    assert p.score == 0 and p.display.startswith("remainder__b is spread")
    scaled = make_pipeline(ColumnTransformer([text], remainder=StandardScaler()),
                           LogisticRegression())
    assert check(tmp_path, "coefficient-scale", scaled, df).score == 1
    assert check(tmp_path, "coefficient-scale", DecisionTreeClassifier(), table()).mode == \
        "notApplicable"


def test_impurity_importance(tmp_path):
    df = table()
    forest = RandomForestClassifier(20, random_state=0)
    assert check(tmp_path, "impurity-importance", forest, df).score == 1  # all alike
    df["flag"] = (df.d > 0).astype(int)
    p = check(tmp_path, "impurity-importance", forest, df)
    assert p.score == 0 and "flag" not in p.display


def test_a_regression_project_runs_every_check(tmp_path):
    df = table(800)
    df["y"] = 1000 + 50 * (df.a + df.b) + np.random.default_rng(4).normal(0, 20, len(df))
    for name in [c for c in REGISTRY if c in rubric.CODES and REGISTRY[c].requires == ["model"]]:
        check(tmp_path, name, Ridge(), df, 'metric = "rmse"', refit=True)


# ---------------------------------------------------------------- IDs


def test_every_check_has_an_id_and_the_new_ones_cost_nothing():
    checks = {a.id for a in REGISTRY.values() if a.kind == "check"}
    assert checks == set(rubric.CODES)
    weight = {r["id"]: r["weight"] for c in CATEGORIES if c["id"] == "health"
              for r in c["auditRefs"]}
    assert set(weight) == checks
    tips = {c["name"] for c in rubric.CHECKS.values() if c["level"] != "issue"}
    assert all(weight[t] == 0 for t in tips)


def load(tmp_path, text: str, **more):
    (tmp_path / "plumb.toml").write_text(text)
    return config.load(tmp_path, **more)


def test_a_check_is_ignored_by_id_or_name(tmp_path):
    s = load(tmp_path, '[checks]\nignore = ["mlr301", "ds-lint"]', ignore=["MLR310"])
    assert s.ignore == {"overfitting", "ds-lint", "default-settings"}


@pytest.mark.parametrize(("text", "complaint"), [
    ('[checks]\nignore = ["MLR999"]', "no check 'MLR999'"),
    ('[checks]\nignore = "MLR301"', "must be a list"),
    ('[checks]\nignroe = []', "ignroe"),
    ('[checks]\nignore = ["MLR201"]\n[budget.audits]\ntrain-test-overlap = "error"',
     "also ignored")])
def test_mistakes_in_ignore_are_named(tmp_path, text, complaint):
    with pytest.raises(ValueError, match=complaint):
        load(tmp_path, text)


def test_a_budget_can_name_a_check_by_id(tmp_path):
    assert load(tmp_path, '[budget.audits]\nmlr201 = "error"').budget.audits == \
        {"train-test-overlap": "error"}


def test_ids_reach_every_report(tmp_path, capsys):
    check(tmp_path, "default-settings", RandomForestClassifier(), table(400))
    assert main(["audit", str(tmp_path), "-q"]) == 0
    assert "MLR310 The model was trained with default settings" in capsys.readouterr().out
    out = tmp_path / ".plumb"
    lhr = json.loads((out / "report.json").read_text())
    assert lhr["audits"]["default-settings"]["code"] == "MLR310"
    assert lhr["audits"]["overfitting"]["scoreDisplayMode"] == "ignored"
    assert "MLR301" in lhr["configSettings"]["ignore"]
    assert {a["code"] for a in lhr["actions"]} >= {"MLR310"}
    link = "CHECKS.md#mlr310"
    assert link in (out / "report.md").read_text() and link in (out / "report.html").read_text()
    assert "Turned off" in (out / "report.html").read_text()


def test_plumb_checks_lists_and_explains(capsys):
    assert main(["checks"]) == 0
    assert set(HERE.findall(capsys.readouterr().out)) == set(rubric.CHECKS)
    assert main(["checks", "mlr201"]) == 0
    assert "SKD017" in capsys.readouterr().out
    assert main(["checks", "MLR999"]) == 2
