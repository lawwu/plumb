"""Load XGBoost and LightGBM models and make them behave like fitted scikit-learn estimators.

Every model check speaks the scikit-learn estimator protocol: ``predict``,
``predict_proba``, ``classes_``, ``clone`` then ``fit`` for refits. Three kinds
of model arrive at plumb:

- scikit-learn estimators and Pipelines, including the scikit-learn-style
  wrappers ``XGBClassifier``, ``XGBRegressor``, ``LGBMClassifier`` and
  ``LGBMRegressor``. These already speak the protocol.
- Native boosters (``xgboost.Booster``, ``lightgbm.Booster``), saved with
  ``save_model`` (``.json``/``.ubj`` for XGBoost, ``.txt`` for LightGBM) or
  pickled. ``BoosterClassifier`` and ``BoosterRegressor`` wrap them. ``.bst`` is
  the name Vertex AI's prebuilt XGBoost container expects, so it reads as XGBoost.
- Either library's model plus text columns. Both libraries take categorical
  features only as the pandas ``category`` dtype, while a CSV reads as text, so
  ``ToCategory`` converts them first, inside a Pipeline that ``clone`` and
  refits carry along.

Refitting a native booster needs its training parameters. LightGBM writes them
into its model file. XGBoost keeps them in a pickle but not in a ``save_model``
file, which stores only the trees and the objective; for one of those, set
``[model] params`` in plumb.toml, or refits use XGBoost's defaults and the
report says so.

The libraries are optional: install ``plumb[xgboost]`` or ``plumb[lightgbm]``.
Nothing here imports them until a model needs them.
"""

from __future__ import annotations

import json
import warnings
from inspect import signature
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, TransformerMixin
from sklearn.pipeline import Pipeline

from plumb.gatherers.data import is_numeric
from plumb.lgb_check import check_text_model

FRAMEWORKS = ("sklearn", "xgboost", "lightgbm")
NATIVE_EXT = {".json": "xgboost", ".ubj": "xgboost", ".bst": "xgboost", ".txt": "lightgbm"}
CLASSIFY_OBJECTIVES = {
    "xgboost": ("binary:logistic", "multi:softprob", "multi:softmax"),
    "lightgbm": ("binary", "multiclass", "multiclassova", "softmax", "ova", "ovr"),
}
# LightGBM model-file parameters that must not carry into a refit: the round
# count is passed separately, and early stopping has no validation set here.
LGB_DROP = {"num_iterations", "num_iteration", "n_iter", "num_tree", "num_trees", "num_round",
            "num_rounds", "nrounds", "num_boost_round", "n_estimators", "max_iter",
            "early_stopping_round", "early_stopping_rounds", "early_stopping", "n_iter_no_change",
            "input_model", "output_model", "saved_feature_importance_type", "data",
            "valid", "categorical_feature", "categorical_column", "cat_feature",
            "categorical_features"}
# XGBoost training parameters read from a pickled booster's config.
XGB_KEYS = ("objective", "num_class", "eta", "max_depth", "min_child_weight", "subsample",
            "colsample_bytree", "colsample_bylevel", "colsample_bynode", "lambda", "alpha",
            "gamma", "max_delta_step", "tree_method", "max_bin", "grow_policy", "max_leaves",
            "max_cat_to_onehot", "max_cat_threshold", "scale_pos_weight", "seed",
            "base_score", "booster")


def _require(framework: str):
    try:
        if framework == "xgboost":
            import xgboost
            return xgboost
        import lightgbm
        return lightgbm
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(f"this model needs {framework}: pip install 'plumb[{framework}]'") from e


def framework_of(model) -> str:
    """Which library the model's final estimator comes from."""
    est = model.steps[-1][1] if isinstance(model, Pipeline) else model
    if isinstance(est, _Booster):
        return est.framework
    root = type(est).__module__.split(".")[0]
    return root if root in ("xgboost", "lightgbm") else "sklearn"


def describe(model) -> str:
    """The model's type for the report, e.g. ``XGBClassifier`` or ``lightgbm.Booster (binary)``."""
    if isinstance(model, _Booster):
        return f"{model.framework}.Booster ({model.params.get('objective', '?')})"
    return type(model).__name__


def load_model(path: Path, framework: str | None = None, params: dict | None = None):
    """Load a model file, wrapping a native booster so it speaks the estimator protocol.

    ``framework`` decides how the file is read; by default the extension does
    (``.json``/``.ubj``/``.bst`` XGBoost, ``.txt`` LightGBM, anything else a pickle).
    """
    path = Path(path)
    if framework is not None and framework not in FRAMEWORKS:
        raise ValueError(f"[model] framework must be one of {FRAMEWORKS}, got {framework!r}")
    native = framework if framework in ("xgboost", "lightgbm") else None
    if native is None and framework is None:
        native = NATIVE_EXT.get(path.suffix.lower())
    if native == "xgboost" and path.suffix.lower() in (".json", ".ubj", ".bst"):
        xgb = _require("xgboost")
        booster = xgb.Booster()
        with warnings.catch_warnings():  # ".bst" isn't an extension XGBoost names; it guesses
            warnings.simplefilter("ignore", UserWarning)
            booster.load_model(str(path))
        return wrap_booster(booster, params, from_file=True)
    if native == "lightgbm" and path.suffix.lower() == ".txt":
        lgb = _require("lightgbm")
        check_text_model(path)
        return wrap_booster(lgb.Booster(model_file=str(path)), params)
    return wrap_booster(joblib.load(path), params)


def wrap_booster(obj, params: dict | None = None, from_file: bool = False):
    """Wrap a native booster; return anything else unchanged."""
    root = type(obj).__module__.split(".")[0]
    if type(obj).__name__ != "Booster" or root not in ("xgboost", "lightgbm"):
        return obj
    if root == "xgboost":
        found, rounds = _xgb_params(obj), obj.num_boosted_rounds()
        source = "the pickled booster's config"
        if from_file:
            found = {k: found[k] for k in ("objective", "num_class") if k in found}
            source = "XGBoost defaults (a save_model file stores no training parameters)"
    else:
        found, rounds = _lgb_params(obj), obj.current_iteration()
        source = "the LightGBM model file"
    if params:
        found = {**found, **params}
        source = "plumb.toml [model] params" + (f" over {source}" if not from_file else "")
    objective = str(found.get("objective", ""))
    if objective.startswith(("rank:", "lambdarank", "rank_xendcg", "survival:")):
        raise ValueError(f"plumb can't score a {objective} model: ranking and survival "
                         "objectives have no classification or regression metric")
    is_clf = objective.startswith(CLASSIFY_OBJECTIVES[root])
    cls = BoosterClassifier if is_clf else BoosterRegressor
    est = cls(framework=root, params=found, num_boost_round=int(rounds))
    est.booster_ = obj
    est.params_source_ = source
    names = obj.feature_names if root == "xgboost" else obj.feature_name()
    if names:
        est.feature_names_in_ = np.asarray(names, dtype=object)
    if is_clf:
        n = int(found.get("num_class", 0) or 0)
        est.classes_ = np.arange(max(2, n))
    return est


def _xgb_params(booster) -> dict[str, Any]:
    cfg = json.loads(booster.save_config())
    flat: dict[str, Any] = {}

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, (dict, list)):
                    walk(v)
                elif k in XGB_KEYS and k not in flat:
                    flat[k] = v
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(cfg)
    out: dict[str, Any] = {}
    for k, v in flat.items():  # the config stores every value as a string
        try:
            out[k] = json.loads(v) if isinstance(v, str) else v
        except ValueError:
            out[k] = v
    if out.get("num_class") in (0, 1):
        out.pop("num_class")
    if str(out.get("objective", "")).startswith("binary:"):
        out.pop("base_score", None)  # re-estimated from the labels on each refit
    return out


def _lgb_params(booster) -> dict[str, Any]:
    params = dict(getattr(booster, "params", None) or {})
    params = {k: v for k, v in params.items() if k not in LGB_DROP and v not in ("", None)}
    params["verbose"] = -1
    return params


class _Booster(BaseEstimator):
    """A native XGBoost or LightGBM booster behind the estimator protocol.

    ``fit`` retrains with ``params`` for ``num_boost_round`` rounds, so
    ``clone(est).fit(X, y)`` is the refit the reproducibility and
    feature-minimization checks need.
    """

    classes_: np.ndarray  # classifiers only
    params_source_: str  # where refit parameters came from; set by wrap_booster

    def __init__(self, framework: str = "xgboost", params: dict | None = None,
                 num_boost_round: int = 100):
        self.framework = framework
        self.params = params
        self.num_boost_round = num_boost_round

    def _train(self, X: pd.DataFrame, y, w) -> None:
        params = dict(self.params or {})
        if self.framework == "xgboost":
            xgb = _require("xgboost")
            dtrain = xgb.DMatrix(X, label=y, weight=w, enable_categorical=True)
            self.booster_ = xgb.train(params, dtrain, num_boost_round=self.num_boost_round)
        else:
            lgb = _require("lightgbm")
            data = lgb.Dataset(X, label=y, weight=w, params={"verbose": -1})
            self.booster_ = lgb.train(params, data, num_boost_round=self.num_boost_round)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)

    def _raw(self, X: pd.DataFrame) -> np.ndarray:
        if self.framework == "xgboost":
            xgb = _require("xgboost")
            return np.asarray(self.booster_.predict(xgb.DMatrix(X, enable_categorical=True)))
        return np.asarray(self.booster_.predict(X))


class BoosterClassifier(ClassifierMixin, _Booster):
    def fit(self, X, y, sample_weight=None):
        self.classes_, codes = np.unique(np.asarray(y), return_inverse=True)
        self._train(X, codes, sample_weight)
        return self

    def predict_proba(self, X) -> np.ndarray:
        p = self._raw(X)
        if p.ndim == 1:
            if str((self.params or {}).get("objective", "")) == "multi:softmax":
                raise ValueError("multi:softmax predicts labels, not probabilities")
            return np.column_stack([1 - p, p])
        return p

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class BoosterRegressor(RegressorMixin, _Booster):
    def fit(self, X, y, sample_weight=None):
        self._train(X, np.asarray(y, dtype=float), sample_weight)
        return self

    def predict(self, X) -> np.ndarray:
        return self._raw(X)


class ToCategory(TransformerMixin, BaseEstimator):
    """Turn text columns into the pandas ``category`` dtype, with categories fixed at fit.

    Fixing the categories at fit means a test or serving frame missing some
    values still gets the training frame's categories, and an unseen value
    becomes missing rather than a new code.
    """

    def __init__(self, columns: list[str] | None = None):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None):
        cols = self.columns if self.columns is not None else \
            [c for c in X.columns if not is_numeric(X[c])]
        self.categories_ = {c: sorted(pd.unique(X[c].dropna())) for c in cols}
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for c, cats in self.categories_.items():
            X[c] = pd.Categorical(X[c].where(X[c].isin(cats)), categories=cats)
        return X


def adapt(model, X_train: pd.DataFrame):
    """Put a ``ToCategory`` step in front of a booster when the data has text columns.

    scikit-learn models and Pipelines are left alone: they bring their own
    encoders. The step is fitted on ``X_train`` so the already-trained model sees
    the categories it would have seen in training.
    """
    if framework_of(model) == "sklearn" or isinstance(model, Pipeline):
        return model
    text = [c for c in X_train.columns if not is_numeric(X_train[c])]
    if not text:
        return model
    cast = ToCategory(text).fit(X_train)
    return Pipeline([("plumb_categories", cast), ("model", model)])


def fit(model, X, y, weight=None):
    """``model.fit``, with a weight for each row passed to the step that learns from the label."""
    if weight is None:
        return model.fit(X, y)
    name, last = "", model
    while isinstance(last, Pipeline):
        step, last = last.steps[-1]
        name += f"{step}__"
    takes = signature(last.fit).parameters if hasattr(last, "fit") else {}
    if "sample_weight" not in takes:
        raise ValueError(f"{type(last).__name__}.fit takes no sample_weight, so plumb can't refit "
                         "it with [data] weight")
    return model.fit(X, y, **{f"{name}sample_weight": weight})


THREAD_PARAMS = {"xgboost": "nthread", "lightgbm": "num_threads"}
THREAD_ALIASES = {"nthread", "nthreads", "n_jobs", "num_thread", "num_threads"}


def _cap(value, n: int) -> int:
    """The user's thread count if it is a real one below ``n``, else ``n``."""
    return value if isinstance(value, int) and 0 < value < n else n


def limit_threads(model, n: int):
    """Limit an unfitted model to ``n`` threads where a parameter controls it.

    XGBoost and LightGBM pick their own thread count, so an OpenMP limit alone
    may not hold. In scikit-learn, ``n_jobs=None`` already means one worker.
    """
    params = model.get_params(deep=True)
    estimators = {"": model, **{f"{k}__": v for k, v in params.items()
                                if hasattr(v, "get_params") and not isinstance(v, type)}}
    updates = {}
    for prefix, est in estimators.items():
        own = est.get_params(deep=False)
        if isinstance(est, _Booster):
            key = THREAD_PARAMS[est.framework]
            native = dict(own["params"] or {})
            asked = [native.pop(a) for a in THREAD_ALIASES & set(native)]
            native[key] = _cap(asked[0] if asked else None, n)
            updates[f"{prefix}params"] = native
        elif "n_jobs" in own and not (own["n_jobs"] is None and framework_of(est) == "sklearn"):
            updates[f"{prefix}n_jobs"] = _cap(own["n_jobs"], n)
    return model.set_params(**updates) if updates else model
