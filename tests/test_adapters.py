"""XGBoost and LightGBM models: loading, wrapping, refits and a full audit."""

from __future__ import annotations

import textwrap
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import get_scorer

from plumb import adapters, config, runner

xgb = pytest.importorskip("xgboost")
lgb = pytest.importorskip("lightgbm")

FEATURES = ["signal", "signal2", "noise1", "plan"]


def _frame(seed: int, n: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "when": pd.date_range("2025-01-01", periods=n, freq="h"),
        "signal": rng.normal(size=n),
        "signal2": rng.normal(size=n),
        "noise1": rng.normal(size=n),
        "plan": rng.choice(["basic", "plus", "pro"], n),
    })
    lift = df["plan"].map({"basic": -0.5, "plus": 0.0, "pro": 0.5})
    df["y"] = (df["signal"] + 0.7 * df["signal2"] + lift + rng.normal(0, 0.8, n) > 0).astype(int)
    return df


def _categorical(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["plan"] = X["plan"].astype("category")
    return X


@pytest.fixture
def frames():
    df = _frame(1, 1600)
    return df[:1200].reset_index(drop=True), df[1200:].reset_index(drop=True)


def _auc(model, X, y) -> float:
    return float(get_scorer("roc_auc")(model, X, y))


def test_xgboost_native_json_wraps_and_matches_booster(frames, tmp_path):
    train, test = frames
    params = {"objective": "binary:logistic", "eta": 0.1, "max_depth": 3, "seed": 0}
    booster = xgb.train(params, xgb.DMatrix(_categorical(train[FEATURES]), label=train["y"],
                                            enable_categorical=True), 40)
    booster.save_model(tmp_path / "m.json")

    raw = adapters.load_model(tmp_path / "m.json")
    assert isinstance(raw, adapters.BoosterClassifier)
    assert list(raw.feature_names_in_) == FEATURES
    assert "defaults" in raw.params_source_  # save_model keeps no training parameters
    model = adapters.adapt(raw, train[FEATURES])
    expected = booster.predict(xgb.DMatrix(_categorical(test[FEATURES]), enable_categorical=True))
    np.testing.assert_allclose(model.predict_proba(test[FEATURES])[:, 1], expected, rtol=1e-6)

    tuned = adapters.load_model(tmp_path / "m.json", params={"eta": 0.1, "max_depth": 3,
                                                             "seed": 0})
    refit = clone(adapters.adapt(tuned, train[FEATURES])).fit(train[FEATURES], train["y"])
    assert _auc(refit, test[FEATURES], test["y"]) == pytest.approx(
        _auc(model, test[FEATURES], test["y"]), abs=1e-9)


@pytest.mark.filterwarnings("ignore:.*UBJSON:UserWarning")
def test_vertex_bst_file_reads_as_xgboost(frames, tmp_path):
    train, _ = frames
    X = train[["signal", "signal2"]]
    xgb.train({"objective": "binary:logistic"}, xgb.DMatrix(X, label=train["y"]),
              5).save_model(tmp_path / "model.bst")
    model = adapters.load_model(tmp_path / "model.bst")
    assert isinstance(model, adapters.BoosterClassifier)
    assert model.predict_proba(X).shape == (len(X), 2)


def test_lightgbm_native_txt_refits_with_its_own_parameters(frames, tmp_path):
    train, test = frames
    booster = lgb.train({"objective": "binary", "learning_rate": 0.1, "num_leaves": 7,
                         "seed": 0, "verbose": -1},
                        lgb.Dataset(_categorical(train[FEATURES]), label=train["y"]), 40)
    booster.save_model(tmp_path / "m.txt")

    raw = adapters.load_model(tmp_path / "m.txt")
    assert raw.params["num_leaves"] == 7 and raw.num_boost_round == 40
    model = adapters.adapt(raw, train[FEATURES])
    refit = clone(model).fit(train[FEATURES], train["y"])
    np.testing.assert_allclose(refit.predict_proba(test[FEATURES]),
                               model.predict_proba(test[FEATURES]), rtol=1e-6)


@pytest.mark.parametrize("make", [
    lambda: xgb.XGBClassifier(n_estimators=40, max_depth=3, enable_categorical=True,
                              random_state=0),
    lambda: lgb.LGBMClassifier(n_estimators=40, random_state=0, verbose=-1),
])
def test_sklearn_style_boosters_read_text_columns(frames, make):
    train, test = frames
    fitted = make().fit(_categorical(train[FEATURES]), train["y"])
    assert adapters.framework_of(fitted) in ("xgboost", "lightgbm")
    with pytest.raises(ValueError):  # what plumb hands it without the adapter: text columns
        _auc(fitted, test[FEATURES], test["y"])
    model = adapters.adapt(fitted, train[FEATURES])
    assert _auc(model, test[FEATURES], test["y"]) == pytest.approx(
        _auc(fitted, _categorical(test[FEATURES]), test["y"]))


def test_to_category_fixes_categories_at_fit():
    cast = adapters.ToCategory(["plan"]).fit(pd.DataFrame({"plan": ["b", "a", "b"]}))
    out = cast.transform(pd.DataFrame({"plan": ["a", "zzz"]}))
    assert list(out["plan"].cat.categories) == ["a", "b"]
    assert out["plan"].isna().tolist() == [False, True]


def test_sklearn_models_are_left_alone(frames):
    from sklearn.linear_model import LogisticRegression

    train, _ = frames
    model = LogisticRegression().fit(train[["signal"]], train["y"])
    assert adapters.adapt(model, train[["signal"]]) is model
    assert adapters.wrap_booster(model) is model


def test_unknown_framework_is_rejected(tmp_path):
    (tmp_path / "plumb.toml").write_text('[model]\npath = "m.bin"\nframework = "catboost"\n')
    with pytest.raises(ValueError, match="framework"):
        config.load(tmp_path)


@pytest.mark.parametrize("kind", ["xgb_sklearn", "lgb_native"])
def test_full_audit_of_a_booster(frames, tmp_path, kind):
    train, test = frames
    (tmp_path / "data").mkdir()
    train.to_csv(tmp_path / "data/train.csv", index=False)
    test.to_csv(tmp_path / "data/test.csv", index=False)
    X = _categorical(train[FEATURES])
    if kind == "xgb_sklearn":
        path = "model.joblib"
        joblib.dump(xgb.XGBClassifier(n_estimators=40, max_depth=3, enable_categorical=True,
                                      random_state=0).fit(X, train["y"]), tmp_path / path)
    else:
        path = "model.txt"
        lgb.train({"objective": "binary", "seed": 0, "verbose": -1},
                  lgb.Dataset(X, label=train["y"]), 40).save_model(tmp_path / path)
    (tmp_path / "plumb.toml").write_text(textwrap.dedent(f"""
        [data]
        train = "data/train.csv"
        test = "data/test.csv"
        label = "y"
        time_column = "when"
        features = {FEATURES!r}
        slices = ["plan"]

        [model]
        path = "{path}"
        max_refits = 8
    """).replace("'", '"'))
    lhr = runner.run(config.load(Path(tmp_path)))
    a = lhr["audits"]
    errors = {k: v.get("errorMessage") for k, v in a.items() if v["scoreDisplayMode"] == "error"}
    assert errors == {}
    assert lhr["environment"]["framework"] == ("xgboost" if kind == "xgb_sklearn" else "lightgbm")
    assert a["model-loads"]["score"] == 1.0
    assert a["training-reproducible"]["score"] == 1.0
    assert a["feature-minimization"]["scoreDisplayMode"] == "numeric"
