"""Ranges, the alert budget, dates that hurt, time or overfitting, and reasons for single rows.

Each is run on made-up data where the right answer is known.
"""

from __future__ import annotations

import subprocess

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import get_scorer, roc_auc_score
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from plumb import config, runner
from plumb.audits.base import fmt, pct
from plumb.gatherers import closer
from plumb.gatherers.data import group_labels
from plumb.gatherers.model import METRICS, Metric
from plumb.report import html


def numbers(n, names="abc", seed=0):
    return pd.DataFrame(np.random.default_rng(seed).normal(size=(n, len(names))),
                        columns=list(names))


def audit(root, train, test, model, data="", extra=""):
    features = [c for c in train if len(c) == 1 and c != "y"]
    weight = train["w8"].to_numpy(float) if "w8" in train else None
    model.fit(train[features], train["y"], sample_weight=weight)
    train.to_csv(root / "train.csv", index=False)
    test.to_csv(root / "test.csv", index=False)
    joblib.dump(model, root / "m.joblib")
    (root / "plumb.toml").write_text(
        f'[data]\ntrain = "train.csv"\ntest = "test.csv"\nlabel = "y"\nfeatures = {features}\n'
        f'{data}\n[model]\npath = "m.joblib"\nmax_refits = 2\n{extra}\n')
    return runner.run(config.load(root))


# ---------------------------------------------------------------- decimals


@pytest.mark.parametrize(("value", "text"), [
    (0.8512, "0.851"), (0.0042, "0.0042"), (0.00031, "0.00031"), (0, "0.000"), (12.3456, "12.346"),
    (-0.0042, "-0.0042"), (1e-30, "0.00000000"), (float("inf"), "inf"), (None, "–")])
def test_small_numbers_keep_two_figures(value, text):
    assert fmt(value) == text


@pytest.mark.parametrize(("value", "text"), [
    (0.5, "50.0%"), (0.0123, "1.2%"), (0.0042, "0.42%"), (0.00008, "0.0080%"), (0, "0.0%"),
    (1, "100.0%"), (None, "–")])
def test_small_shares_do_not_show_as_none(value, text):
    assert pct(value) == text


# ------------------------------------------------------------------ ranges


@pytest.mark.parametrize("name", METRICS)
def test_looked_up_predictions_score_like_the_model(name):
    X = numbers(400)
    metric = Metric(name, *METRICS[name])
    y = (X.a + X.b > 0).astype(int) if metric.classes else X.a
    m = (LogisticRegression() if metric.classes else LinearRegression()).fit(X[["b", "c"]], y)
    at = np.arange(100, 300)
    want = get_scorer(METRICS[name][0])(m, X[["b", "c"]].iloc[at], y.iloc[at])
    assert metric.score(closer.by_row(m, X[["b", "c"]]), at, y.iloc[at]) == pytest.approx(want)


def test_the_range_of_a_mean_is_the_textbook_one():
    x = np.random.default_rng(0).normal(size=4000)
    got = closer.margin(lambda k: x[k].mean(), pd.Series(x), False)
    assert got == pytest.approx(1.96 * x.std() / 4000 ** 0.5, rel=0.35)


def test_ranges_hold_the_true_value_about_95_times_in_100():
    """AUC with 3% positives: the kind of score a formula for a mean gets wrong."""
    def draw(rng, n):
        y = rng.random(n) < 0.03
        return y, rng.normal(size=n) + 1.0 * y
    truth = roc_auc_score(*draw(np.random.default_rng(99), 2_000_000))
    held = 0
    for seed in range(200):
        y, s = draw(np.random.default_rng(seed), 1500)
        half = closer.margin(lambda k, y=y, s=s: roc_auc_score(y[k], s[k]), pd.Series(y), True)
        held += abs(roc_auc_score(y, s) - truth) <= half
    assert 0.89 <= held / 200 <= 0.99


def test_rows_about_the_same_person_are_not_counted_as_new_evidence():
    x = np.random.default_rng(0).normal(size=300)
    x, person = np.repeat(x, 10), np.repeat(np.arange(300), 10)
    score, y = (lambda k: x[k].mean()), pd.Series(x)
    apart = closer.margin(score, y, False)
    together = closer.margin(score, y, False, person)
    assert together > 2 * apart
    assert closer.about(pd.DataFrame({"id": person}), ["id"]) is not None
    assert closer.about(pd.DataFrame({"id": range(5)}), ["id"]) is None


def test_too_few_positives_give_no_range():
    y = pd.Series([1] * 4 + [0] * 500)
    assert closer.margin(lambda k: 0.5, y, True) is None


def test_slices_show_ranges_train_rows_and_rare_rates(tmp_path):
    X = numbers(6000)
    rng = np.random.default_rng(1)
    X["y"] = (X.a - 3.4 + 0.5 * rng.normal(size=6000) > 0).astype(int) | (rng.random(6000) < .01)
    X["region"] = np.where(np.arange(6000) % 10 == 0, 2.0, 1.0)
    X.loc[5, "region"] = np.nan  # train's column is read as floats, test's as whole numbers
    a = audit(tmp_path, X[:3000], X[3000:].astype({"region": int}),
              DecisionTreeClassifier(max_depth=2, random_state=0), 'slices = ["region"]')
    rows = {r["group"]: r for r in a["audits"]["slice-quality"]["details"]["items"]}
    assert rows["1"]["n_train"] == 2699 and rows["2"]["n_train"] == 300
    assert " to " in rows["1"]["range"]
    assert rows["1"]["rate"] not in ("0%", "0.0%", "0.00") and float(rows["1"]["rate"][:-1]) < 1
    page = html.render(a)
    assert "Train rows" in page and "95% range" in page


def test_a_gap_that_could_be_chance_says_so(tmp_path):
    X = numbers(3000)
    X["y"] = (X.a + np.random.default_rng(1).normal(size=3000) > 0).astype(int)
    X["part"] = "big"
    test = X[2000:].reset_index(drop=True)
    low = test.index[(test.a > 0) == (test.y == 1)][:20].union(
        test.index[(test.a > 0) != (test.y == 1)][:14])
    test.loc[low, "part"] = "small"
    a = audit(tmp_path, X[:2000], test, LogisticRegression(), 'slices = ["part"]')
    a = a["audits"]["slice-quality"]
    (small,) = [r for r in a["details"]["items"] if r["group"] == "small"]
    assert small["flag"] == "⚠ maybe chance" and "could be chance" in a["warnings"][0]


def test_groups_read_the_same_with_and_without_missing_values():
    assert list(group_labels(pd.Series([1.0, np.nan, 2.0]))) == ["1", "nan", "2"]
    assert list(group_labels(pd.Series([1, 2]))) == ["1", "2"]
    assert list(group_labels(pd.Series([1.5, 2.0]))) == ["1.5", "2.0"]
    assert list(group_labels(pd.Series(["x", True]))) == ["x", "True"]


# ------------------------------------------------------------ alert budget


def test_recall_at_a_budget_by_hand():
    score = np.array([.9, .8, .7, .6, .5, .4, .3, .2, .1, .0])
    positive = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1], dtype=bool)
    found, rows, cutoff = closer.caught(score, positive, None, [0.1, 0.3, 1.0])
    np.testing.assert_allclose(found, [1 / 3, 2 / 3, 1])
    np.testing.assert_allclose(rows, [1, 3, 10])
    np.testing.assert_allclose(cutoff, [.9, .7, .0])


def test_equal_scores_share_what_a_budget_catches():
    """A model that gives every row the same score finds nothing, whatever order the rows are in."""
    positive = np.arange(100) < 10
    found, _, _ = closer.caught(np.ones(100), positive, None, [0.1])
    assert found[0] == pytest.approx(0.1)


def test_a_weighted_row_counts_like_repeated_rows():
    rng = np.random.default_rng(0)
    score, positive = rng.normal(size=500).round(1), rng.random(500) < 0.2
    w = np.where(positive, 1, 25)
    got, _, cut = closer.caught(score, positive, w.astype(float), [0.01, 0.05, 0.3])
    want, _, cut2 = closer.caught(np.repeat(score, w), np.repeat(positive, w), None,
                                  [0.01, 0.05, 0.3])
    np.testing.assert_allclose(got, want)
    np.testing.assert_allclose(cut, cut2)


def test_the_flagged_rows_fit_the_budget():
    score = np.arange(100.0)
    assert list(closer.flagged_rows(score, None, 0.05, 1)) == [99, 98, 97, 96, 95]
    assert len(closer.flagged_rows(score, None, 0.01, 20)) == 20
    w = np.where(score > 90, 1.0, 25.0)
    assert len(closer.flagged_rows(score, w, 9 / w.sum(), 1)) == 9


def test_the_report_shows_recall_and_lift(tmp_path):
    X = numbers(4000)
    X["y"] = (X.a + 0.5 * np.random.default_rng(1).normal(size=4000) > 2).astype(int)
    a = audit(tmp_path, X[:2000], X[2000:], LogisticRegression(), extra="alert_budget = 0.02")
    alerts = a["audits"]["alert-budget"]
    assert alerts["displayValue"].startswith("top 2.0%: recall ") and not alerts["warnings"]
    assert a["environment"]["alerts"]["lift"] > 10
    assert "of rows: recall" in html.render(a)


@pytest.mark.parametrize("model", [LinearSVC(), DummyClassifier()])
def test_the_budget_works_for_any_two_class_score(tmp_path, model):
    X = numbers(800)
    X["y"] = np.where(X.a > 0, "yes", "no")
    a = audit(tmp_path, X[:400], X[400:], model)["audits"]["alert-budget"]
    assert a["scoreDisplayMode"] == "informative" and a["warnings"]


def test_a_regression_has_no_alert_budget(tmp_path):
    X = numbers(400)
    X["y"] = X.a + X.b / 3
    a = audit(tmp_path, X[:200], X[200:], LinearRegression())["audits"]
    assert a["alert-budget"]["scoreDisplayMode"] == "notApplicable"
    assert not [k for k, v in a.items() if v["scoreDisplayMode"] == "error"]


@pytest.mark.parametrize("bad", ["0", "1", "5", "true", '"1%"'])
def test_a_budget_is_a_share(tmp_path, bad):
    (tmp_path / "plumb.toml").write_text(f"[model]\nalert_budget = {bad}\n")
    with pytest.raises(ValueError, match="share of rows"):
        config.load(tmp_path)


# ------------------------------------------------------------------- dates


def days(n_train, n_test, per_day=60, seed=0):
    """Rows over consecutive days: train up to 31 March 2025, test after it."""
    n = (n_train + n_test) * per_day
    X = numbers(n, seed=seed)
    start = pd.Timestamp("2025-04-01") - pd.Timedelta(days=n_train)
    X["when"] = start + pd.to_timedelta(np.arange(n) // per_day, unit="D")
    noise = np.random.default_rng(seed + 100).normal(size=n)
    X["y"] = (X.a + 0.6 * noise > 0.8).astype(int)
    return X, X.when < "2025-04-01"


@pytest.mark.parametrize("metric", ["roc_auc", "average_precision", "f1", "accuracy", "f1_macro"])
def test_a_planted_bad_day_is_found(tmp_path, metric):
    """On 4 July the labels have nothing to do with the features."""
    X, early = days(90, 120)
    day = X.when == "2025-07-04"
    X.loc[day, "y"] = 1 - X.loc[day, "y"]
    lhr = audit(tmp_path, X[early], X[~early], LogisticRegression(), 'time_column = "when"',
                f'metric = "{metric}"')
    a = lhr["audits"]["bad-dates"]
    assert a["score"] == 0.0
    assert [r["date"] for r in a["details"]["items"]] == ["2025-07-04"]
    (todo,) = [t for t in lhr["actions"] if t["audits"] == ["bad-dates"]]
    assert todo["where"] == ["2025-07-04"]


def test_a_bad_day_is_found_in_a_regression(tmp_path):
    X, early = days(60, 80)
    X["y"] = X.a + 0.2 * X.b + 0.2 * np.random.default_rng(3).normal(size=len(X))
    X.loc[X.when == "2025-05-20", "y"] += 3
    a = audit(tmp_path, X[early], X[~early], LinearRegression(), 'time_column = "when"')
    assert [r["date"] for r in a["audits"]["bad-dates"]["details"]["items"]] == ["2025-05-20"]


def test_ordinary_days_are_rarely_named():
    """AUC on 30 ordinary days, many times over."""
    named = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        positive = rng.random(1800) < 0.1
        score = rng.normal(size=1800) + positive
        harms = closer._auc_harm(score, positive, np.ones(1800))
        assert abs(harms.sum()) < 1e-9
        named += len(closer.dates_that_hurt(harms, np.repeat(np.arange(30), 60))) > 0
    assert named <= 2


def test_a_slow_decline_names_no_dates(tmp_path):
    X, early = days(90, 120)
    age = np.clip((X.when - pd.Timestamp("2025-04-01")).dt.days, 0, None) / 120
    noise = np.random.default_rng(9).normal(size=len(X))
    X["y"] = ((1 - age) * X.a + age * X.b + 0.6 * noise > 0.8).astype(int)
    a = audit(tmp_path, X[early], X[~early], LogisticRegression(), 'time_column = "when"')
    assert a["audits"]["bad-dates"]["score"] == 1.0


# ------------------------------------------------------ time or overfitting


def loss(lhr):
    a = lhr["audits"]["time-or-overfitting"]
    assert a["scoreDisplayMode"] == "informative", a["explanation"]
    values = [r["value"] for r in a["figure"]["rows"]]
    return a, values[0] - values[1], values[1] - values[2]


def test_a_changed_world_is_not_called_overfitting(tmp_path):
    X, early = days(90, 60)
    X.loc[~early, "y"] = (X.b[~early] > 0.8).astype(int)
    a, fit, time = loss(audit(tmp_path, X[early], X[~early], LogisticRegression(),
                              'time_column = "when"'))
    assert time > 0.2 and abs(fit) < 0.05 and "change over time" in a["figure"]["caption"]


def test_overfitting_is_not_called_change_over_time(tmp_path):
    X, early = days(60, 60)
    X["y"] = (X.a + 3 * np.random.default_rng(3).normal(size=len(X)) > 0).astype(int)
    a, fit, time = loss(audit(tmp_path, X[early], X[~early], DecisionTreeClassifier(random_state=0),
                              'time_column = "when"'))
    assert fit > 0.3 and abs(time) < 0.06 and "is overfitting" in a["figure"]["caption"]


def test_a_person_in_both_parts_would_hide_overfitting(tmp_path):
    """Ten rows per person, with a label the features only identify."""
    rng = np.random.default_rng(0)
    people = pd.DataFrame(rng.normal(size=(300, 3)), columns=list("abc"))
    people["y"] = rng.integers(0, 2, 300)
    people["person"] = np.arange(300)
    X = pd.concat([people] * 10, ignore_index=True)
    X["when"] = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 90, len(X)), unit="D")
    test = X[:300].assign(when=pd.Timestamp("2025-06-01"), person=np.arange(300) + 1000)
    test[list("abc")] = rng.normal(size=(300, 3))
    model = DecisionTreeClassifier(random_state=0)
    _, fit, _ = loss(audit(tmp_path, X, test, model,
                           'time_column = "when"\nid_columns = ["person"]'))
    assert fit > 0.3


def test_a_random_split_cannot_tell_time_from_overfitting(tmp_path):
    X, _ = days(60, 60)
    X = X.sample(frac=1, random_state=0)
    a = audit(tmp_path, X[:3600], X[3600:], LogisticRegression(), 'time_column = "when"')
    a = a["audits"]["time-or-overfitting"]
    assert a["scoreDisplayMode"] == "notApplicable" and "aren't later" in a["explanation"]


# ----------------------------------------------------- reasons for each row


def flagged_for_a(n=3000):
    """Most rows turn on b, but the rare high scores all come from a."""
    X = numbers(n, "abc")
    p = 1 / (1 + np.exp(-(0.8 * X.b - 1)))
    p = np.where(X.a > 1.8, 0.97, p)
    X["y"] = (np.random.default_rng(2).random(n) < p).astype(int)
    return X


def test_shap_explains_the_flagged_rows(tmp_path):
    X = flagged_for_a()
    reasons = {}
    for name, extra in (("all", ""), ("flagged", "\nalert_budget = 0.02")):
        (tmp_path / name).mkdir()
        lhr = audit(tmp_path / name, X[:1500], X[1500:],
                    RandomForestClassifier(60, max_depth=5, random_state=0),
                    extra="explain = true" + extra)
        reasons[name] = lhr["audits"]["row-reasons"]
    top = reasons["flagged"]["details"]["items"][0]
    assert top["reason"] == "a" and top["rows"] >= 27  # of 30
    assert reasons["all"]["details"]["items"][0]["reason"] == "b"
    assert reasons["flagged"]["score"] == 1.0 and "flagged rows" in reasons["flagged"]["displayValue"]
    assert "alert_budget" in reasons["all"]["warnings"][0]


def test_reasons_that_swap_on_retraining_fail(tmp_path):
    X = numbers(240, "abcdefgh")
    X["y"] = (X.a + X.b + 3 * np.random.default_rng(3).normal(size=240) > 0).astype(int)
    lhr = audit(tmp_path, X[:120], X[120:], DecisionTreeClassifier(random_state=0),
                extra="explain = true")
    assert lhr["audits"]["row-reasons"]["score"] == 0.0
    assert [t for t in lhr["actions"] if t["audits"] == ["row-reasons"]]


# ------------------------------------------------------------ files in git


def test_the_flagged_files_come_first(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    for k in range(20):
        (tmp_path / f"a{k:02}.csv").write_text("x\n1\n")
    (tmp_path / "z.csv").write_text("x\n" + "1\n" * 700_000)
    subprocess.run(["git", "-C", str(tmp_path), "add", "."], check=True)
    items = runner.run(config.load(tmp_path))["audits"]["data-in-git"]["details"]["items"]
    assert items[0]["file"] == "z.csv" and items[0]["flag"] and len(items) == 15


# ------------------------------------------------------- weights, end to end


def test_everything_runs_with_weights_and_rare_positives(tmp_path):
    """1 in 25 negatives kept, as when positives are rare."""
    X, early = days(90, 90, per_day=100)
    X["y"] = (X.a + 0.5 * np.random.default_rng(1).normal(size=len(X)) > 2).astype(int)
    keep = (X.y == 1) | (np.random.default_rng(2).random(len(X)) < 0.25)
    X["w8"] = np.where(X.y == 1, 1, 4)
    X["part"] = np.where(X.b > 0, "hi", "lo")
    X, early = X[keep], early[keep]
    lhr = audit(tmp_path, X[early], X[~early], RandomForestClassifier(30, max_depth=5,
                                                                      random_state=0),
                'time_column = "when"\nweight = "w8"\nslices = ["part"]',
                'metric = "average_precision"\nexplain = true\nalert_budget = 0.01')
    assert not {k: v["explanation"] for k, v in lhr["audits"].items()
                if v["scoreDisplayMode"] == "error"}
    assert 0.015 < runner_rate(lhr) < 0.05


def test_a_gap_no_slice_can_reach_is_pointed_out(tmp_path):
    """Average precision near 0.02 can't fall by 0.05."""
    X = numbers(6000)
    X["y"] = (np.random.default_rng(1).random(6000) < 0.02).astype(int)
    X["part"] = np.where(X.b > 0, "hi", "lo")
    a = audit(tmp_path, X[:3000], X[3000:], LogisticRegression(), 'slices = ["part"]',
              'metric = "average_precision"')
    assert "nothing here can fail" in a["audits"]["slice-quality"]["warnings"][-1]


def runner_rate(lhr):
    shown = lhr["audits"]["alert-budget"]["displayValue"]
    return float(shown.split("positives are ")[1].split("%")[0]) / 100
