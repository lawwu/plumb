"""SHAP importance: the values are right, related features are found, unstable reasons are too."""

from __future__ import annotations

import warnings
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from plumb import config, rubric, runner
from plumb.audits import REGISTRY
from plumb.gatherers import explain
from plumb.report import html


def numbers(n: int, cols: str = "abcd", seed: int = 0) -> pd.DataFrame:
    return pd.DataFrame(np.random.default_rng(seed).normal(size=(n, len(cols))), columns=list(cols))


def values(model, background, rows, seed=0):
    return explain.shap_values(model, background, rows, np.random.default_rng(seed))


def test_a_linear_models_values_are_exact():
    X = numbers(200)
    m = LinearRegression().fit(X, X @ np.array([3, -2, 1, 0]))
    got = values(m, X[:50], X[50:70])[:, :, 0]
    np.testing.assert_allclose(got, (X[50:70] - X[:50].mean()) * [3, -2, 1, 0], atol=1e-9)


def test_values_match_the_shap_library():
    shap: Any = pytest.importorskip("shap")
    maskers: Any = pytest.importorskip("shap.maskers")
    X = numbers(400, "abcde")
    y = (X.a + X.b * X.c + X.d > 0).astype(int)
    m = RandomForestClassifier(20, max_depth=5, random_state=0).fit(X, y)
    background, rows = X[:30], X[30:50]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        masker = maskers.Independent(background, max_samples=30)
        exact = shap.TreeExplainer(m, masker, model_output="probability").shap_values(rows)
    ours = np.mean([values(m, background, rows, s)[:, :, 0] for s in range(30)], axis=0)
    assert np.abs(ours - exact[..., 1]).mean() < 0.05 * np.abs(exact).mean()


def test_values_add_up_for_text_missing_values_and_many_classes():
    X = numbers(300, "ab").assign(kind=lambda d: np.where(d.a > 0, "x", "y"))
    X.loc[::9, "b"] = np.nan
    X["kind"] = X["kind"].astype("category")
    y = pd.cut(X.a, 3, labels=["lo", "mid", "hi"]).astype(str)
    m = make_pipeline(make_column_transformer((OneHotEncoder(), ["kind"]), remainder="passthrough"),
                      DecisionTreeClassifier(max_depth=4)).fit(X, y)
    background, rows = X[:40], X[40:60]
    got = values(m, background, rows)
    assert got.shape == (20, 3, 3)
    np.testing.assert_allclose(got.sum(axis=1) + m.predict_proba(background).mean(axis=0),
                               m.predict_proba(rows), atol=1e-9)


def test_one_feature_takes_all_the_credit():
    X = numbers(100, "a")
    m = LinearRegression().fit(X, 2 * X.a)
    np.testing.assert_allclose(values(m, X[:20], X[20:30])[:, 0, 0],
                               2 * (X.a[20:30] - X.a[:20].mean()))


def test_stand_ins_are_found_and_unrelated_features_are_not():
    X = numbers(2000)
    X["a_copy"] = X.a + np.random.default_rng(1).normal(0, 0.02, 2000)
    X["b_squared"] = X.b ** 2  # no linear correlation with b
    X["c_band"] = pd.cut(X.c, 12).astype(str)
    X["d"] = X.d.where(X.d < 1)  # some missing
    assert abs(X.b.corr(X.b_squared)) < 0.1
    groups = {frozenset(g) for g in explain.related_groups(X, 0.8)}
    assert groups == {frozenset(g) for g in
                      ({"a", "a_copy"}, {"b", "b_squared"}, {"c", "c_band"}, {"d"})}


def test_a_chain_of_links_is_not_one_group():
    a = numbers(3000, "xyz")
    X = pd.DataFrame({"one": a.x, "two": a.x + 0.4 * a.y, "three": a.x + 0.4 * a.y + 0.45 * a.z})
    s = explain.stand_ins(X)
    assert min(s[0, 1], s[1, 2]) > 0.75 > s[0, 2]
    assert max(map(len, explain.related_groups(X, 0.75))) == 2


@pytest.mark.parametrize("n", [0, 1])
def test_constant_and_single_features_have_no_stand_ins(n):
    X = pd.DataFrame({"k": 1, **{f"x{i}": range(50) for i in range(n)}}, index=range(50))
    assert explain.related_groups(X, 0.8) == [[c] for c in X]


def project(root, X, y, model, extra="explain = true", code="", test_y=None):
    half = len(X) // 2
    d = X.assign(y=y)
    d[:half].to_csv(root / "train.csv", index=False)
    d[half:].to_csv(root / "test.csv", index=False)
    joblib.dump(model.fit(X[:half], y[:half]), root / "m.joblib")
    (root / "code.py").write_text(code)
    (root / "plumb.toml").write_text(
        '[data]\ntrain = "train.csv"\ntest = "test.csv"\nlabel = "y"\n'
        f'[model]\npath = "m.joblib"\nmax_refits = 2\n{extra}\n')
    return runner.run(config.load(root))


def clear(n=1200):
    X = numbers(n)
    return X, (X.a + 0.5 * X.b + 0.3 * np.random.default_rng(5).normal(size=n) > 0).astype(int)


def test_a_steady_model_passes_and_its_related_features_are_shown_together(tmp_path):
    X, y = clear()
    X["a_copy"] = X.a + np.random.default_rng(1).normal(0, 0.02, len(X))
    lhr = project(tmp_path, X, y, RandomForestClassifier(30, max_depth=5, random_state=0))
    related, stable = (lhr["audits"][c] for c in ("related-features", "explanation-stability"))
    assert related["score"] == 0.0 and stable["score"] == 1.0
    together, *alone = related["figure"]["rows"]
    assert together["value"] > max(r["value"] for r in alone) + 0.1
    assert related["figure"]["rows"][1]["label"] in {"a", "a_copy"}
    (todo,) = [a for a in lhr["actions"] if a["audits"] == ["related-features"]]
    assert todo["group"] == "later" and todo["where"] == ["a + a_copy"]
    page = html.render(lhr)
    section = page.split('id="explanation-stability"')[1].split("</details>")[0]
    assert section.count('class="range"') == len(stable["figure"]["rows"])


def test_reasons_that_change_on_retraining_fail(tmp_path):
    """Few rows, weak signal and an unpruned tree: it splits on different noise every time."""
    X = numbers(120, "abcdefgh")
    y = (X.a + 3 * np.random.default_rng(3).normal(size=120) > 0).astype(int)
    lhr = project(tmp_path, X, y, DecisionTreeClassifier(random_state=0))
    a = lhr["audits"]["explanation-stability"]
    assert a["score"] < 0.9
    (todo,) = [x for x in lhr["actions"] if x["audits"] == ["explanation-stability"]]
    assert todo["group"] == "next" and todo["where"]


def test_a_model_that_only_guesses_has_no_reasons_worth_giving(tmp_path):
    X, y = clear(300)
    a = project(tmp_path, X, y, DummyClassifier(strategy="prior"))["audits"]
    assert a["explanation-stability"]["score"] == 0.0
    assert "no better than guessing" in a["explanation-stability"]["warnings"][0]


@pytest.mark.parametrize(("extra", "code", "runs"), [
    ("", "", False), ("", "import shap", True), ("explain = false", "import shap", False),
    ("explain = true", "", True)])
def test_it_runs_for_projects_that_explain_their_model(tmp_path, extra, code, runs):
    X, y = clear(300)
    lhr = project(tmp_path, X, y, LogisticRegression(), extra, code)
    mode = lhr["audits"]["explanation-stability"]["scoreDisplayMode"]
    assert mode == ("numeric" if runs else "notApplicable")


def test_without_refits_only_the_related_features_are_checked(tmp_path):
    X, y = clear(300)
    a = project(tmp_path, X, y, LogisticRegression(), "explain = true\nrefit = false")["audits"]
    assert a["related-features"]["score"] == 1.0
    assert a["explanation-stability"]["scoreDisplayMode"] == "notApplicable"


def test_weights_decide_which_rows_are_explained():
    X = numbers(400)
    m = RandomForestRegressor(10, random_state=0).fit(X, X.a.where(X.b > 0, X.c))
    w = (X.b > 0).to_numpy(float)
    got = explain.measure(m, X, X.a.where(X.b > 0, X.c), X, w, w, classes=False, related=0.8,
                          jobs=1)
    share = {g["features"][0]: g["share"] for g in got["groups"]}
    assert share["a"] > 5 * share["c"]


def test_the_result_does_not_depend_on_the_number_of_jobs():
    X, y = clear(300)
    m = RandomForestClassifier(10, random_state=0).fit(X, y)
    one, four = (explain.measure(m, X, y, X, None, None, classes=True, related=0.8, jobs=j)
                 for j in (1, 4))
    assert one == four


def test_the_checks_name_the_rules_they_test():
    for check in ("related-features", "explanation-stability"):
        (rule,) = REGISTRY[check].refs
        assert rubric.SPEC_RULES[rule]["judged_by"] == "measurement"
        assert rubric.SPEC_RULES[rule]["weight"] == 0


def test_explain_must_be_true_or_false(tmp_path):
    (tmp_path / "plumb.toml").write_text('[model]\nexplain = "yes"\n')
    with pytest.raises(ValueError, match="true or false"):
        config.load(tmp_path)
