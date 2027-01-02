"""Checks on how the model fits and how it was set up, after skore's automated checks.

What to look for, and the default limits, come from skore
(https://docs.skore.probabl.ai/stable/user_guide/automated_checks.html). ``plumb checks`` lists
which of its checks each one is like. They are shown at weight 0, so they never change a score.
Where a gap in scores decides, it must also be larger than chance explains.
"""

from __future__ import annotations

from typing import Any

from plumb.audits.base import NotApplicable, Product, audit, dots, fmt, pct, table
from plumb.audits.checks import _axis, _ends, _model, _need, _range
from plumb.gatherers.fitting import needed
from plumb.gatherers.model import ModelEval

CLEAR = {"share": 0.05, "floor": 0.01}  # a real difference between two models
SPREAD = 2.0  # inputs this many times more spread out than others can't be compared
MANY, FEW = 0.5, 10  # distinct values: more than this share of rows, and no more than this


def _clear(ev: ModelEval, gain: float, margin: float | None, reference: float) -> bool:
    return gain >= needed(ev.metric, reference, **CLEAR) and (margin is None or gain > margin)


def _names(found: list[str], most: int = 4) -> str:
    return ", ".join(found[:most]) + (f" and {len(found) - most} more" if len(found) > most else "")


# ---------------------------------------------------------------- how it fits


@audit("overfitting", "Training and test scores are close",
       "The model's score on the rows it was trained on, beside its score on test. Fails when "
       "train is better by more than overfit_gap of the test score, by at least 0.03 for a score "
       "between 0 and 1, and by more than chance. Some models, such as random forests, always "
       "score far better on their own training rows: judge those by the test score. With a "
       "time_column, time-or-overfitting says how much of the gap is change over time.",
       ["model"], failure_title="The model scores much better on its training rows",
       group="model")
def _overfit(a, s):
    ev = _model(a)
    x, show = _need(ev, "fit"), ev.metric.show
    gap = x["train"] - x["test"]
    limit = needed(ev.metric, x["test"], s.tol("overfit_gap"), 0.03)
    bad = gap >= limit and (x["margin"] is None or gap > x["margin"])
    return Product(0.0 if bad else 1.0, "binary",
                   f"{ev.metric.name}: train {fmt(show(x['train']))} · test {fmt(show(x['test']))}",
                   figure=dots("The model on rows it learned from, and on new ones",
                               _axis(ev).replace(" on test", "").replace(" on weighted test rows", ""),
                               f"A gap of {fmt(limit)} or more is flagged. This one is "
                               f"{fmt(gap)}.",
                               [{"label": k, "value": show(x[k]), "text": fmt(show(x[k])),
                                 "flag": k == "train"} for k in ("train", "test")]) if bad
                   else None)


@audit("underfitting", "The model has learned something",
       "Fails when the model is no clearly better than a dummy model, which ignores the features, "
       "on its own training rows and on test. beats-baselines looks at test alone; a model that "
       "fails here too hasn't learned at all, so more test data won't help.",
       ["model"], failure_title="The model does no better than guessing, even on its training "
       "rows", group="model")
def _underfit(a, s):
    ev = _model(a)
    x, show = _need(ev, "fit"), ev.metric.show
    dummy = _need(ev, "baselines")["dummy"]
    learned = x["train"] - x["dummy_train"] >= needed(ev.metric, x["dummy_train"], **CLEAR)
    works = x["test"] - dummy >= needed(ev.metric, dummy, **CLEAR)
    return Product(1.0 if learned or works else 0.0, "binary",
                   f"{ev.metric.name}: train {fmt(show(x['train']))} (dummy "
                   f"{fmt(show(x['dummy_train']))}) · test {fmt(show(x['test']))} (dummy "
                   f"{fmt(show(dummy))})")


@audit("strong-baseline", "Gradient boosting with default settings does no better",
       "plumb trains scikit-learn's HistGradientBoosting on the same rows and features, with its "
       "default settings, and scores both on the same test rows. Fails when it is better by 5% "
       "of your score, by at least 0.01 for a score between 0 and 1, and by more than chance.",
       ["model"], failure_title="Gradient boosting with default settings does better",
       group="model")
def _strong(a, s):
    ev = _model(a)
    x, value, show = _need(ev, "strong"), _need(ev, "value"), ev.metric.show
    better = _clear(ev, x["gain"], x["margin"], value)
    return Product(0.0 if better else 1.0, "binary",
                   f"{ev.metric.name}: yours {fmt(show(value))} · gradient boosting "
                   f"{fmt(show(x['value']))}",
                   figure=dots("Your model against gradient boosting", _axis(ev),
                               "Both were trained and scored on the same rows.",
                               [{"label": k, "value": show(v), "text": fmt(show(v)),
                                 "flag": k == "yours"}
                                for k, v in (("yours", value), ("gradient boosting", x["value"]))])
                   if better else None)


@audit("slower-than-baseline", "The model is worth the time it takes",
       "Compares the time to train, and to predict the test rows, with the linear baseline's on "
       "this machine. Fails when either takes at least slowdown times as long and a second more, "
       "and the model doesn't score clearly better than the linear one. With [model] refit = "
       "false, only predicting is timed.",
       ["model"], failure_title="The model is slower than a linear one and no better",
       group="model")
def _slow(a, s):
    ev = _model(a)
    x = _need(ev, "speed")
    t, linear = x["seconds"], _need(ev, "baselines")["simple"]
    rows: list[dict[str, Any]] = [{"what": what, "yours": t[mine], "linear": t[theirs],
             "times": t[mine] / max(t[theirs], 1e-9)}
            for what, mine, theirs in (("train", "fit", "linear fit"),
                                       ("predict", "predict", "linear predict")) if mine in t]
    slow = [r for r in rows if r["times"] >= s.tol("slowdown") and r["yours"] - r["linear"] >= 1]
    better = _clear(ev, x["gain"], x["margin"], linear)
    return Product(0.0 if slow and not better else 1.0, "binary",
                   " · ".join(f"{r['what']} {r['yours']:.2f} s (linear {r['linear']:.2f} s)"
                              for r in rows)
                   + (", and it scores clearly better" if slow and better else ""))


@audit("uneven-folds", "The score holds across parts of the training data",
       "plumb cuts train into five runs of rows, by time_column or else as they lie in the file, and "
       "scores each with a model trained on the other four. Rows from one source or period "
       "usually sit together, so a run that differs can show where the data does. Rows that "
       "share id_columns stay together. A part fails when its score differs from the "
       "average of the others by more than their ranges explain. Five comparisons are made, so "
       "each is held to 1%.",
       ["model"], failure_title="The score is very different on one part of the training data",
       group="model")
def _uneven(a, s):
    ev = _model(a)
    if not s.model.refit:
        raise NotApplicable("[model] refit = false")
    x = _need(ev, "folds")
    if x is None:
        raise NotApplicable("a part of train has too few rows, or lacks a class, as it does "
                            "when a file is sorted by label")
    bad = [f for f in x["folds"] if f["uneven"]]
    m = ev.metric.name
    unit = "" if a["data"].time_column else "rows "

    def where(f):
        first, last = (v.removesuffix(" 00:00:00") for v in (f["first"], f["last"]))
        return f"{unit}{first} to {last}"
    return Product(0.0 if bad else 1.0, "binary",
                   f"{m} over 5 parts: {fmt(x['mean'])} on average, {fmt(x['spread'])} standard "
                   "deviation" + (f"; {_names([where(f) for f in bad])} stands out"
                                  if bad else ""),
                   table([("fold", "Part"), ("where", "From"), ("rows", "Rows"), ("value", m), ("range", "95% range"),
                          ("flag", "")],
                         [{"fold": f["fold"], "where": where(f), "rows": f["rows"], "value": fmt(f["value"]),
                           "range": _range(f), "flag": "⚠" if f["uneven"] else ""}
                          for f in x["folds"]]),
                   figure=dots("The score on each part of the training data", f"{m} on rows the "
                               "model wasn't trained on", "The bar is a 95% range.",
                               [{"label": where(f), "value": f["value"], **_ends(f),
                                 "text": fmt(f["value"]), "flag": f["uneven"]}
                                for f in x["folds"]], [(x["mean"], "average")]) if bad else None)


@audit("dominant-feature", "No single feature does all the work",
       "Compares the whole model with a depth-3 tree on each feature alone, on test, by AUC (or "
       "R² for a number). Fails when a feature alone comes within 10% of what the model gains "
       "over guessing. single-feature-leakage flags a feature that nearly solves the task; this "
       "finds one the model leans on, however good the model is.",
       ["model"], failure_title="One feature alone does about as well as the whole model",
       group="model")
def _dominant(a, s):
    ev = _model(a)
    x = _need(ev, "dominant")
    if x is None:
        raise NotApplicable("needs a model of two or more features whose scores can be compared")
    metric = x["features"][0]["metric"]
    guess = 0.5 if metric == "AUC" else 0.0
    gain = x["whole"] - guess
    if gain < 0.05:
        raise NotApplicable("the whole model is about as good as guessing")
    bad = [r for r in x["features"] if r["score"] - guess >= 0.9 * gain]
    top = x["features"][0]
    return Product(0.0 if bad else 1.0, "binary",
                   f"{metric}: whole model {fmt(x['whole'])} · {top['feature']} alone "
                   f"{fmt(top['score'])}",
                   table([("feature", "Feature"), ("score", f"{metric} alone")],
                         [{"feature": r["feature"], "score": fmt(r["score"])} for r in bad])
                   if bad else None)


# ---------------------------------------------------------------- how it is judged


@audit("rare-classes", "The metric suits how common each class is",
       "A class is rare when its share of the training rows is under 40% of an even one: under "
       "20% with two classes, or 10% with four. Fails when there is one and the model is judged "
       "by accuracy.",
       ["model"], failure_title="Accuracy hides how the model does on rare classes",
       group="model")
def _rare(a, s):
    ev = _model(a)
    _need(ev, "setup")
    if not ev.classes or len(ev.classes) < 2:
        raise NotApplicable("only for models that predict a class")
    rare = {k: v for k, v in ev.classes.items() if v < 0.4 / len(ev.classes)}
    name, part = next(iter(ev.classes.items()))
    bad = bool(rare) and ev.metric.name == "accuracy"
    return Product(0.0 if bad else 1.0, "binary",
                   f"the rarest class, {name}, is {pct(part)} of training rows; judged by "
                   f"{ev.metric.name}",
                   table([("class", "Class"), ("share", "Share of training rows")],
                         [{"class": k, "share": pct(v)} for k, v in rare.items()])
                   if bad else None)


# ---------------------------------------------------------------- how it was set up


def _search(ev: ModelEval) -> dict:
    _need(ev, "setup")
    if ev.search is None:
        raise NotApplicable("the saved model holds no hyperparameter search, such as "
                            "GridSearchCV")
    return ev.search


@audit("search-edge", "The best settings are inside the range searched",
       "For a saved GridSearchCV, RandomizedSearchCV or similar. Fails when the best value of a "
       "number setting is the lowest or highest one tried, unless the setting can't go further.",
       ["model"], failure_title="The best settings are at the edge of the search", group="model")
def _edge(a, s):
    edges = _search(_model(a))["edges"]
    return Product(0.0 if edges else 1.0, "binary",
                   _names([f"{e['setting']} = {e['best']:g} is the {e['side']} tried"
                           for e in edges]),
                   table([("setting", "Setting"), ("best", "Best"), ("tried", "Tried")], edges)
                   if edges else None)


def _advice(rows: list[dict]) -> str:
    return "; ".join(f"{r['model']}: {', '.join(r['settings'])}" for r in rows)


@audit("search-gaps", "The search covers the settings that usually matter",
       "For a saved search. Fails when it left out settings that usually matter for the kind of "
       "model it tuned. Settings that do the same job, such as max_depth and min_samples_leaf, "
       "count as one.",
       ["model"], failure_title="The search left out settings that usually matter",
       group="model")
def _gaps(a, s):
    gaps = _search(_model(a))["gaps"]
    if gaps is None:
        raise NotApplicable("plumb has no list of settings for this kind of model")
    return Product(0.0 if gaps else 1.0, "binary", _advice(gaps))


@audit("default-settings", "The model's settings were chosen",
       "Fails when every setting that shapes what the model learns is at its default. A random "
       "seed, a thread count or class weights don't count as tuning.",
       ["model"], failure_title="The model was trained with default settings", group="model")
def _defaults(a, s):
    ev = _model(a)
    _need(ev, "setup")
    if ev.search is not None:
        raise NotApplicable("the settings were searched")
    if ev.defaults is None:
        raise NotApplicable("plumb has no list of settings for this kind of model")
    bad = ev.defaults["untuned"]
    return Product(0.0 if bad else 1.0, "binary",
                   f"settings to try first: {_advice(bad)}" if bad else "")


# ---------------------------------------------------------------- its features


@audit("correlated-features", "No two features move together",
       "Spearman's rank correlation between every pair of number columns in train. Fails when "
       "any is at least correlation, in either direction. related-features also finds links "
       "that aren't a steady rise or fall, but only runs when the project explains its model.",
       ["model"], failure_title="Some features move together", group="model")
def _correlated(a, s):
    pairs = _need(_model(a), "correlated")
    if pairs is None:
        raise NotApplicable("needs between 2 and 1,000 number columns")
    return Product(0.0 if pairs else 1.0, "binary",
                   f"{len(pairs)} pair{'' if len(pairs) == 1 else 's'} with a correlation of "
                   f"{s.tol('correlation'):g} or more" if pairs else "",
                   table([("a", "Feature"), ("b", "Moves with"), ("r", "Correlation")],
                         [{**p, "r": round(p["r"], 3)} for p in pairs[:15]]) if pairs else None)


@audit("coefficient-scale", "A linear model's coefficients can be compared",
       "Looks at the columns as the linear model gets them, after any scaling. Fails when the "
       "most spread out has over twice the standard deviation of the least: a coefficient's size "
       "then depends on the feature's units. Columns with two values, such as one-hot ones, are "
       "left out.",
       ["model"], failure_title="Coefficients can't be compared: the inputs are on different "
       "scales", group="model")
def _scale(a, s):
    x = _need(_model(a), "scale")
    if x is None:
        raise NotApplicable("only for linear models of up to 1,000 columns")
    spread = [r for r in x["spread"] if r["std"] > 0]
    if len(spread) < 2:
        raise NotApplicable("fewer than two of the model's inputs take more than two values")
    high, low = spread[0], spread[-1]
    ratio = high["std"] / low["std"]
    return Product(0.0 if ratio > SPREAD else 1.0, "binary",
                   f"{high['feature']} is spread {ratio:,.3g} times as wide as {low['feature']}",
                   table([("feature", "Input"), ("std", "Standard deviation")],
                         [{**r, "std": float(f"{r['std']:.3g}")} for r in spread[:15]])
                   if ratio > SPREAD else None)


@audit("impurity-importance", "Built-in feature importance is safe to read",
       "A tree model's feature_importances_ favors features with many different values, because "
       "there are more places to split them. Fails when a feature with a different value in over "
       "half of the rows gets above average importance, and others it is compared with have 10 "
       "values or fewer.",
       ["model"], failure_title="Built-in feature importance favors some of these features",
       group="model")
def _impurity(a, s):
    x = _need(_model(a), "impurity")
    if x is None:
        raise NotApplicable("only for models with feature_importances_")
    rows = x["features"]
    many = [r for r in rows if r["values"] > MANY * x["rows"] and r["share"] > 1 / len(rows)]
    bad = many if any(r["values"] <= FEW for r in rows) else []
    return Product(0.0 if bad else 1.0, "binary",
                   f"may be overstated: {_names([r['feature'] for r in bad])}" if bad else "",
                   table([("feature", "Feature"), ("share", "Importance"),
                          ("values", "Different values"), ("flag", "")],
                         [{**r, "share": pct(r["share"]), "flag": "⚠" if r in bad else ""}
                          for r in rows[:15]]) if bad else None)
