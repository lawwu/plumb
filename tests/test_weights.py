"""[data] weight: a row that stands for 25 must count like 25 rows, everywhere."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from plumb import adapters, config, runner
from plumb.gatherers.data import DataGatherer, drift, weights_of
from plumb.gatherers.model import METRICS, Metric
from plumb.research_worker import evaluate


def frame(seed: int, n: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = (rng.random(n) < 1 / (1 + np.exp(1.5 - 1.5 * x[:, 0]))).astype(int)
    return pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2],
                         "group": np.where(x[:, 1] > 0, "hi", "lo"), "y": y,
                         "w": np.where(y == 0, 4, 1)})


def repeated(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df.index.repeat(df["w"])].reset_index(drop=True)


FEATURES = ["a", "b", "c"]


def project(root, train, test, model=None, extra=""):
    import joblib

    root.mkdir(exist_ok=True)
    train.to_csv(root / "train.csv", index=False)
    test.to_csv(root / "test.csv", index=False)
    joblib.dump(model or adapters.fit(LogisticRegression(), train[FEATURES], train["y"],
                                      train["w"].to_numpy(float)), root / "m.joblib")
    (root / "plumb.toml").write_text(
        '[data]\ntrain = "train.csv"\ntest = "test.csv"\nlabel = "y"\nslices = ["group"]\n'
        f'weight = "w"\n{extra}[model]\npath = "m.joblib"\nmetric = "average_precision"\n')
    return config.load(root)


def gather(settings):
    from plumb.gatherers.model import ModelGatherer

    ds = DataGatherer().gather(settings, {})
    ev = ModelGatherer().gather(settings, {"data": ds})
    assert ds is not None and ev is not None
    return ds, ev


@pytest.mark.parametrize("name", METRICS)
def test_every_metric_counts_a_weighted_row_like_repeated_rows(name):
    df, scorer = frame(1, 400), METRICS[name]
    m = (Ridge() if name in {"r2", "rmse", "mae"} else LogisticRegression()).fit(
        df[FEATURES], df["y"])
    metric, big = Metric(name, *scorer), repeated(df)
    assert metric.score(m, df[FEATURES], df["y"], df["w"].to_numpy(float)) == pytest.approx(
        metric.score(m, big[FEATURES], big["y"]))


def test_weighted_drift_equals_drift_on_repeated_rows():
    a, b = frame(1, 300), frame(2, 300)
    a["b"], b["b"] = a["b"].round(1), b["b"].round(1)  # ties
    a.loc[::7, "c"] = np.nan
    cols = ["a", "b", "c", "group"]
    got = drift(a, b, cols, a["w"].to_numpy(float), None)
    want = drift(repeated(a), b, cols)
    assert {r["feature"]: r["stat"] for r in got} == pytest.approx(
        {r["feature"]: r["stat"] for r in want})
    ones = drift(a, b, ["b"], np.ones(300), None)[0]["stat"]
    assert ones == pytest.approx(ks_2samp(a["b"], b["b"]).statistic)


def test_sampling_alone_is_not_drift():
    """Train keeps 1 in 4 negatives; the other data keeps them all."""
    full, other = frame(1, 20_000), frame(2, 5_000)
    kept = full[(full["y"] == 1) | (np.arange(len(full)) % 4 == 0)]
    stat = {w is None: drift(kept, other, ["a"], w)[0]["stat"]
            for w in (None, kept["w"].to_numpy(float))}
    assert stat[True] > 0.1
    assert stat[False] < 0.04


def test_an_audit_scores_weighted_rows_like_repeated_rows(tmp_path):
    train, test = frame(1, 800), frame(2, 500)
    ds, ev = gather(project(tmp_path / "p", train, test))
    assert ds.features == [*FEATURES, "group"] and ev.weighted and not ev.errors
    big = repeated(test)
    metric = Metric("average_precision", *METRICS["average_precision"])
    model = LogisticRegression().fit(train[FEATURES], train["y"], train["w"])
    assert ev.value == pytest.approx(metric.score(model, big[FEATURES], big["y"]), abs=1e-6)
    assert ev.value < metric.score(model, test[FEATURES], test["y"]) - 0.1
    # Precision for a dummy model is the share of positives: the weighted one.
    assert ev.baselines["dummy"] == pytest.approx(big["y"].mean())
    for r in ev.slices:
        part = big[big["group"] == r["group"]]
        assert r["value"] == pytest.approx(metric.score(model, part[FEATURES], part["y"]), abs=1e-6)
        assert r["n"] == (test["group"] == r["group"]).sum()
    assert ev.reproducibility is not None and ev.reproducibility["identical_refits"]
    assert ev.reproducibility["refit_score"] == pytest.approx(ev.value)
    assert "weighted average_precision" in _html(tmp_path / "p")


def _html(root) -> str:
    from plumb.report import html

    return html.render(runner.run(config.load(root)))


def test_test_data_without_weights_is_scored_by_row_and_says_so(tmp_path):
    ds, ev = gather(project(tmp_path / "p", frame(1, 400), frame(2, 300).drop(columns="w")))
    assert ds.train_weight is not None and ds.test_weight is None
    assert not ev.weighted and not ev.errors
    assert any("each test row counts once" in w for w in ds.warnings)


def test_weights_follow_the_sampled_rows(tmp_path):
    s = project(tmp_path / "p", frame(1, 500), frame(2, 400))
    s.model.max_rows = 150
    ds = DataGatherer().gather(s, {})
    assert ds is not None and ds.train_weight is not None and ds.test_weight is not None
    assert len(ds.train_weight) == 150
    assert ds.train_weight.tolist() == ds.train["w"].tolist()
    assert ds.test_weight.tolist() == ds.test["w"].tolist()


def test_a_model_that_takes_no_weights_is_reported_not_refitted_without_them(tmp_path):
    train = frame(1, 400)
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier()).fit(train[FEATURES], train["y"])
    _, ev = gather(project(tmp_path / "p", train, frame(2, 300), knn))
    assert ev.value is not None and ev.reproducibility is None and ev.minimization is None
    assert "KNeighborsClassifier.fit takes no sample_weight" in ev.errors["reproducibility"]


def test_a_model_trained_on_the_weights_is_refused(tmp_path):
    train = frame(1, 300)
    leaky = LogisticRegression().fit(train[["a", "w"]], train["y"])
    with pytest.raises(ValueError, match="trained on the weight column"):
        gather(project(tmp_path / "p", train, frame(2, 300), leaky))


def test_weights_reach_the_last_step_of_nested_pipelines():
    df = frame(1, 300)
    inner = make_pipeline(StandardScaler(), LogisticRegression())
    a = adapters.fit(make_pipeline(StandardScaler(), inner), df[FEATURES], df["y"], df["w"])
    x = StandardScaler().fit_transform(df[FEATURES])
    b = LogisticRegression().fit(x, df["y"], df["w"])
    np.testing.assert_allclose(a[-1][-1].coef_, b.coef_, rtol=1e-4)


@pytest.mark.parametrize("framework", ["xgboost", "lightgbm"])
def test_native_boosters_train_on_the_weights(framework):
    pytest.importorskip(framework)
    df = frame(1, 2000)
    params = {"objective": "binary:logistic"} if framework == "xgboost" else \
        {"objective": "binary", "verbose": -1}
    est = adapters.BoosterClassifier(framework, params, 30)
    mean = [adapters.fit(est, df[FEATURES], df["y"], w).predict_proba(df[FEATURES])[:, 1].mean()
            for w in (None, df["w"].to_numpy(float))]
    assert mean[0] == pytest.approx(df["y"].mean(), abs=0.03)
    assert mean[1] < mean[0] - 0.1


@pytest.mark.parametrize("bad", [[1, None], [1, -1], [0, 0], [1, float("inf")], ["1", "x"]])
def test_bad_weights_are_an_error(bad):
    with pytest.raises(ValueError, match="weight column"):
        weights_of(pd.Series(bad, name="w"), "train")


@pytest.mark.parametrize("line", ['weight = "y"', 'weight = "a"\nfeatures = ["a"]'])
def test_the_weight_column_has_one_job(tmp_path, line):
    (tmp_path / "plumb.toml").write_text(f'[data]\nlabel = "y"\n{line}\n')
    with pytest.raises(ValueError, match="can't also be"):
        config.load(tmp_path)


def test_research_trains_and_scores_with_the_weights(tmp_path):
    train, test = frame(1, 800), frame(2, 500)
    root = tmp_path / "p"
    project(root, train, test, extra='features = ["a", "b", "c"]\n')
    (root / "build.py").write_text("from sklearn.linear_model import LogisticRegression\n"
                                   "def build():\n    return LogisticRegression()\n")
    with (root / "plumb.toml").open("a") as f:
        f.write('[research]\nbuild = "build.py:build"\nedit = ["build.py"]\n')
    request = {"root": str(root), "code_root": str(root), "metric": None}
    got = evaluate({**request, "mode": "test"})
    _, ev = gather(config.load(root))
    assert got["score"] == pytest.approx(ev.value)
    folds = evaluate({**request, "mode": "folds"})["folds"]
    assert np.mean(folds) == pytest.approx(got["score"], abs=0.1)
