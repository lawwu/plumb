"""Checks: audits that measure the project's actual data, model and code.

Each check links to the ML Test Score tests and Rules of ML it executes
(``refs``). When a check runs, plumb has executed that test, which is what the
practice audits credit.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from plumb.audits.base import (
    NotApplicable,
    Product,
    audit,
    dots,
    fmt,
    pct,
    share,
    spans,
    table,
)
from plumb.gatherers.data import Dataset
from plumb.gatherers.model import ModelEval

# ---------------------------------------------------------------- data checks


def _no_identity(found: dict[str, Any]) -> list[str]:
    """Without identifiers, a copy and a look-alike can't be told apart."""
    if not found["rows"] or found["identity"]:
        return []
    return ["Matched on feature values alone, so two different people or things with the same "
            "values count as a copy. Name what identifies a row in [data] id_columns to rule "
            "that out"]


def _look_alikes(ds: Dataset) -> str:
    n = ds.overlap["look_alikes"]
    return (f". {n:,} more have the same feature values as a train row but a different "
            f"{' or '.join(ds.overlap['identity'])}, so they aren't copies") if n else ""


@audit("train-test-overlap", "Test rows are not copies of train rows",
       "Exact duplicates across the split inflate every offline metric: the model is "
       "graded on rows it memorized. A copy has the same features, `id_columns` and "
       "`time_column`.",
       ["data"], failure_title="Test rows duplicate train rows", group="data",
       refs=["leakage"])
def _overlap(a, s):
    ds: Dataset = a["data"]
    part, tol = ds.overlap["share"], s.tol("overlap_max")
    figure = share(
        "Test rows the model has already seen",
        f"The red squares are the {part:.1%} of test rows that are also in train. The model can "
        f"get those right from memory. At most {tol:.1%} is allowed.", part)
    return Product(1.0 if part <= tol else 0.0, "binary",
                   f"{ds.overlap['rows']:,} of {ds.n_rows['test']:,} test rows ({part:.1%}) "
                   f"appear in train; budget {tol:.1%}" + _look_alikes(ds),
                   warnings=_no_identity(ds.overlap), figure=figure if part > tol else None)


@audit("single-feature-leakage", "No single feature predicts the label on its own",
       "A depth-3 tree on one feature, fit on train and scored on test. A feature that "
       "alone nearly solves the task is usually the label in disguise (a post-outcome "
       "field, an ID that encodes the target).",
       ["data"], failure_title="A feature alone predicts the label (likely leakage)",
       group="data", refs=["leakage"])
def _leak(a, s):
    ds: Dataset = a["data"]
    th = s.tol("leakage_score")
    bad = [r for r in ds.leakage if r["score"] >= th]
    top = ds.leakage[:8]
    items = [{**r, "score": round(r["score"], 3), "flag": "⚠" if r in bad else ""} for r in top]
    disp = (f"{len(bad)} feature(s) score ≥ {th}: {', '.join(r['feature'] for r in bad)}"
            if bad else f"strongest single feature: {top[0]['feature']} "
            f"({top[0]['metric']} {top[0]['score']:.3f})" if top else "no features scored")
    return Product(0.0 if bad else 1.0, "binary", disp,
                   table([("feature", "Feature"), ("metric", "Metric"), ("score", "Alone"),
                          ("flag", "")], items), figure=_leak_figure(ds.leakage, bad, th))


def _leak_figure(scores: list[dict], bad: list[dict], limit: float) -> dict[str, Any] | None:
    if not scores:
        return None
    metric = scores[0]["metric"]
    base, meaning = (0.5, "0.5 is guessing") if metric == "AUC" else (0.0, "0 is guessing the mean")
    rest = [r for r in scores if r not in bad]
    caption = f"{scores[0]['feature']} on its own scores {scores[0]['score']:.3f}."
    if bad and rest:
        caption += (f" The best feature that isn't flagged, {rest[0]['feature']}, scores "
                    f"{rest[0]['score']:.3f}. A gap like that usually means the label got in.")
    return dots("How well each feature predicts the label by itself",
                f"{metric} on test; {meaning} and 1 is perfect", caption,
                [{"label": r["feature"], "value": r["score"], "text": f"{r['score']:.3f}",
                  "flag": r in bad} for r in scores[:8]],
                [(limit, f"flagged from {limit}")], base=base)


@audit("preprocessing-before-split", "Preprocessors are fit after the train/test split",
       "Fitting a scaler, imputer, encoder or selector on the full dataset and then "
       "splitting leaks test statistics into training. Found statically: a fit on a "
       "preprocessor earlier in the same scope than train_test_split.",
       ["code"], failure_title="A preprocessor is fit before the train/test split",
       group="code", refs=["leakage"])
def _presplit(a, s):
    hits = a["code"].pre_split_fits
    if not any(c.name.endswith("train_test_split") for m in a["code"].modules.values()
               for c in m.calls):
        raise NotApplicable("no train_test_split call in the project")
    items = [{"where": f"{h.path}:{h.fit_line}", "preprocessor": h.preprocessor,
              "split": f"line {h.split_line}"} for h in hits]
    return Product(0.0 if hits else 1.0, "binary",
                   f"{len(hits)} fit(s) before the split" if hits else "",
                   table([("where", "Fit at"), ("preprocessor", "Preprocessor"),
                          ("split", "Split at")], items) if hits else None)


@audit("temporal-split", "Test data comes after training data",
       "Rule #33: train on data up to a date, test on data after it. A random split of "
       "time-ordered data lets the model see the future.",
       ["data"], failure_title="Test data overlaps the training period", group="data",
       refs=["rule-33", "mlts-model-4"])
def _temporal(a, s):
    ds: Dataset = a["data"]
    if ds.temporal is None:
        raise NotApplicable("no time_column in [data]")
    t = ds.temporal
    part = t["test_before_train_end"]
    return Product(1.0 if part == 0 else 0.0, "binary",
                   f"train ends {t['train_max'][:10]}; test starts {t['test_min'][:10]}"
                   + (f"; {part:.0%} of test rows are inside the training period" if part else ""),
                   figure=_period_figure(t))


def _period_figure(t: dict[str, Any]) -> dict[str, Any] | None:
    ends = {k: t[k][:10] for k in ("train_min", "train_max", "test_min", "test_max")}
    if "NaT" in ends.values():
        return None
    # ISO dates sort as text.
    both = max(ends["train_min"], ends["test_min"]), min(ends["train_max"], ends["test_max"])
    if both[0] <= both[1]:
        days = (date.fromisoformat(both[1]) - date.fromisoformat(both[0])).days + 1
        caption = (f"The shaded part is {days:,} days that are in both. Test data should start "
                   "after the training data ends, as new data will.")
    else:
        caption = "Test data starts after the training data ends, as new data will."
    return spans("When the train and test rows are from", caption,
                 [{"label": k, "start": ends[f"{k}_min"], "end": ends[f"{k}_max"]}
                  for k in ("train", "test")], both if both[0] <= both[1] else None)


@audit("schema-conformance", "Inputs conform to the schema inferred from training data",
       "plumb infers a schema from train (types, numeric ranges, category sets, which "
       "columns may be null) and checks the test data, or the serving sample when one "
       "is configured, against it.",
       ["data"], failure_title="Inputs break the training schema", group="data",
       refs=["mlts-data-1", "mlts-monitor-2"])
def _schema(a, s):
    ds: Dataset = a["data"]
    tol = s.tol("schema_violation_max")
    bad = [r for r in ds.conformance if r["share"] > tol]
    n = max(len(ds.schema), 1)
    clean = 1 - len({r["column"] for r in bad}) / n
    items = [{**r, "share": f"{r['share']:.1%}", "flag": "⚠" if r in bad else ""}
             for r in sorted(ds.conformance, key=lambda r: -r["share"])[:15]]
    return Product(clean, "numeric",
                   f"{len({r['column'] for r in bad})} of {n} columns break the schema "
                   f"beyond {tol:.0%} ({ds.drift_against} data)",
                   table([("column", "Column"), ("issue", "Issue"), ("share", "Rows"),
                          ("flag", "")], items)
                   if items else None)


@audit("feature-drift", "Feature distributions match training",
       "Rule #37: measure training/serving skew. Two-sample KS statistic for numeric "
       "features, total variation distance for categorical ones, train against the "
       "serving sample if configured, else against test.",
       ["data"], failure_title="Many features have shifted from training", group="data",
       refs=["rule-37", "mlts-monitor-3"])
def _drift(a, s):
    ds: Dataset = a["data"]
    th, share_max = s.tol("drift_stat"), s.tol("drift_share")
    shifted = [r for r in ds.drift if r["stat"] > th]
    share = len(shifted) / max(len(ds.drift), 1)
    items = [{"feature": r["feature"], "method": r["method"], "stat": round(r["stat"], 3),
              "flag": "shifted" if r["stat"] > th else ""} for r in ds.drift[:12]]
    return Product(1.0 if share <= share_max else max(0.0, 1 - share), "numeric",
                   f"{len(shifted)} of {len(ds.drift)} features shifted (stat > {th}) "
                   f"vs {ds.drift_against}",
                   table([("feature", "Feature"), ("method", "Test"), ("stat", "Statistic"),
                          ("flag", "")], items),
                   figure=dots(
                       f"How far each feature has moved between train and {ds.drift_against}",
                       "Drift statistic; 0 is the same distribution and 1 is no overlap",
                       f"{len(shifted)} of {len(ds.drift)} features are past the line. Up to "
                       f"{share_max:.0%} of them may be.",
                       [{"label": r["feature"], "value": r["stat"], "text": f"{r['stat']:.3f}",
                         "flag": r["stat"] > th} for r in ds.drift],
                       [(th, f"shifted past {th}")], base=0.0))


@audit("null-rate-shift", "Null rates are stable",
       "Rule #10: watch for silent failures. A join that starts dropping, or an upstream "
       "field that goes missing, shows up first as a jump in null rate.",
       ["data"], failure_title="Null rates moved", group="data", refs=["rule-10"])
def _nulls(a, s):
    ds: Dataset = a["data"]
    tol = s.tol("null_shift_max")
    bad = [r for r in ds.null_shift if abs(r["delta"]) > tol]
    items = [{"feature": r["feature"], "train": f"{r['train']:.1%}",
              "other": f"{r[ds.drift_against]:.1%}"} for r in bad[:15]]
    return Product(1.0 if not bad else 0.0, "binary",
                   f"{len(bad)} column(s) moved more than {tol:.0%}" if bad else "",
                   table([("feature", "Feature"), ("train", "Train nulls"),
                          ("other", ds.drift_against.title() + " nulls")], items) if bad else None,
                   figure=dots(
                       "Missing values in the columns that moved",
                       f"Share of rows missing: hollow is train, filled is {ds.drift_against}",
                       f"The longer the line, the bigger the change. More than {tol:.0%} is flagged.",
                       [{"label": r["feature"], "was": r["train"], "value": r[ds.drift_against],
                         "text": f"{r['train']:.1%} → {r[ds.drift_against]:.1%}", "flag": True}
                        for r in sorted(bad, key=lambda r: -abs(r["delta"]))], base=0.0))


@audit("pii-columns", "No columns look like personal data",
       "MLTS Data 4 and 5: use only the data you are allowed to, and keep private data "
       "private. Flags columns whose names or values look like personal data. "
       "If a flagged column is intended, record the decision under [attest].",
       ["data"], failure_title="Columns look like personal data", group="data",
       refs=["mlts-data-4", "mlts-data-5"])
def _pii(a, s):
    ds: Dataset = a["data"]
    return Product(0.0 if ds.pii else 1.0, "binary",
                   ", ".join(r["column"] for r in ds.pii),
                   table([("column", "Column"), ("reason", "Why")], ds.pii) if ds.pii else None)


@audit("degenerate-features", "No constant or ID-like features",
       "A constant column carries no signal; a near-unique integer or string column is "
       "usually an identifier the model can memorize. Both cost serving work for nothing.",
       ["data"], failure_title="Constant or ID-like features", group="data",
       refs=["mlts-data-3", "rule-22"])
def _degenerate(a, s):
    ds: Dataset = a["data"]
    items = [{"feature": f, "why": "constant"} for f in ds.constant] + \
            [{"feature": f, "why": "nearly unique per row (ID-like)"} for f in ds.id_like]
    return Product(1.0 - len(items) / max(len(ds.features), 1), "numeric",
                   f"{len(items)} of {len(ds.features)} features" if items else "",
                   table([("feature", "Feature"), ("why", "Why")], items) if items else None)


@audit("duplicate-rows", "Training rows are not heavily duplicated",
       "Duplicates over-weight some examples and, after a random split, leak across it.",
       ["data"], failure_title="Some training rows are repeated", group="data")
def _dups(a, s):
    ds: Dataset = a["data"]
    share = ds.duplicates["share"]
    return Product(max(0.0, 1 - share * 10), "numeric",
                   f"{ds.duplicates['rows']:,} duplicate train rows ({share:.1%})",
                   warnings=_no_identity(ds.duplicates))


# --------------------------------------------------------------- model checks


def _model(a) -> ModelEval:
    return a["model"]


def _need(ev: ModelEval, key: str) -> Any:
    """The named measurement, or the error that kept it from being taken."""
    if key in ev.errors:
        raise RuntimeError(ev.errors[key])
    return getattr(ev, key, None)


@audit("model-loads", "The model loads and predicts",
       "MLTS Infra 5: the model can be inspected. The minimum is that the artifact loads "
       "outside the training process and predicts on a single row.",
       ["model"], failure_title="The model does not load or predict", group="model",
       refs=["mlts-infra-5"])
def _loads(a, s):
    ev = _model(a)
    _need(ev, "value")
    return Product(1.0, "binary",
                   f"{ev.model_type} · {len(ev.features)} features · "
                   f"{ev.metric.name} {fmt(ev.metric.show(ev.value))}")


@audit("beats-baselines", "The model beats a trivial and a simple baseline",
       "MLTS Model 5 (compare against a simpler model), Rules #1 and #14. plumb fits a "
       "Dummy (prior/mean) and a linear model (logistic or ridge, one-hot + scaling) on "
       "the same train data and scores all three on test.",
       ["model"], failure_title="A simpler model does as well or better", group="model",
       refs=["mlts-model-5", "rule-1", "rule-14"])
def _baselines(a, s):
    ev = _model(a)
    value, baselines = _need(ev, "value"), _need(ev, "baselines")
    m, show = ev.metric, ev.metric.show
    margin = s.tol("simpler_model_margin")
    beats_dummy = value > baselines["dummy"]
    simple_ok = baselines["simple"] - value <= margin
    items = [{"model": f"yours ({ev.model_type})", "value": fmt(show(value))},
             {"model": "linear baseline", "value": fmt(show(baselines["simple"]))},
             {"model": "dummy baseline", "value": fmt(show(baselines["dummy"]))}]
    disp = (f"{m.name}: yours {fmt(show(value))} · linear {fmt(show(baselines['simple']))}"
            f" · dummy {fmt(show(baselines['dummy']))}")
    passed = beats_dummy and simple_ok
    gap = abs(baselines["simple"] - value)
    name = {"dummy": "the dummy model, which ignores the features", "simple": "the linear model"}
    caption = (f"Your model beats {name['dummy']}" + (
        ", and the linear model doesn't beat yours by enough to matter." if passed else ".")
        if beats_dummy else "Your model does no better than " + name["dummy"] + ".")
    if beats_dummy and not simple_ok:
        caption = f"{name['simple'].capitalize()} scores {fmt(gap)} better than yours."
    figure = dots("Your model against two simpler ones", _axis(ev), caption,
                  [{"label": label, "value": show(v), "text": fmt(show(v)),
                    "flag": label == "yours" and not passed}
                   for label, v in (("dummy", baselines["dummy"]), ("linear", baselines["simple"]),
                                    ("yours", value))], base=show(baselines["dummy"]))
    return Product(1.0 if passed else 0.0, "binary", disp,
                   table([("model", "Model"), ("value", m.name)], items), figure=figure)


def _axis(ev: ModelEval) -> str:
    better = "higher" if ev.metric.sign > 0 else "lower"
    rows = "weighted test rows" if ev.weighted else "test"
    return f"{ev.metric.name} on {rows}; {better} is better"


@audit("alert-budget", "What the highest-scored rows catch",
       "People can only follow up so many rows. For the top rows by score: recall is the share of "
       "all positives among them, precision is the share of them that are positive, and lift is "
       "how many times more positives they hold than the same number of random rows. Set [model] "
       "alert_budget to the share of rows someone can follow up. Rows with equal scores have no "
       "order, so a budget that ends among them counts its share of them.",
       ["model"], group="model")
def _alerts(a, s):
    x = _need(_model(a), "alerts")
    if x is None:
        raise NotApplicable("only for models that score rows as one of two classes")
    items = [{"share": pct(r["share"]), "rows": f"{r['rows']:,.0f}", "cutoff": fmt(r["cutoff"]),
              "recall": pct(r["recall"]),
              "range": f"{pct(r['low'])} to {pct(r['high'])}" if "low" in r else "–",
              "precision": pct(r["precision"]), "lift": f"{r['lift']:.1f}×"} for r in x["at"]]
    mine = next(r for r in x["at"] if r["share"] == x["share"])
    warnings = [] if x["chosen"] else [
        "plumb.toml sets no [model] alert_budget, so this shows the usual sizes."]
    return Product(None, "informative",
                   f"top {pct(mine['share'])}: recall {pct(mine['recall'])} · "
                   f"lift {mine['lift']:.1f}× · precision {pct(mine['precision'])} "
                   f"(positives are {pct(x['base_rate'])} of rows)",
                   table([("share", "Flagged"), ("rows", "Test rows"), ("cutoff", "Score from"),
                          ("recall", "Recall"), ("range", "95% range"),
                          ("precision", "Precision"), ("lift", "Lift")], items),
                   warnings=warnings,
                   figure=dots("Positives caught by following up the highest-scored rows",
                               "Recall: the share of all positives that are flagged",
                               f"Following up {pct(mine['share'])} of rows finds "
                               f"{pct(mine['recall'])} of the {x['positives']:,} positives in test, "
                               f"{mine['lift']:.1f} times as many as picking rows at random.",
                               [{"label": f"top {pct(r['share'])}", "value": r["recall"],
                                 **_ends(r), "text": f"{pct(r['recall'])}, lift {r['lift']:.1f}×",
                                 "flag": False} for r in x["at"]], base=0.0))


@audit("slice-quality", "Quality holds on important slices",
       "MLTS Model 6. The primary metric on each group of every [data] slices column "
       "(groups of at least 30 rows), flagged when it falls more than slice_gap below "
       "the overall value. The range is a 95% one: a wide range means too few rows to be sure, "
       "and a flag marked as maybe chance has a range that reaches the overall value.",
       ["model"], failure_title="Quality drops on some slices", group="model",
       refs=["mlts-model-6"])
def _slices(a, s):
    ev = _model(a)
    _need(ev, "slices")
    if not s.data.slices:
        raise NotApplicable("no slices listed in [data]")
    return _gap_product(ev, ev.slices, s.tol("slice_gap"), "slice")


@audit("fairness-gap", "Quality is even across sensitive groups",
       "MLTS Model 7: the model treats people fairly. The same gap "
       "test as slices, on the [data] sensitive columns, plus each group's positive "
       "prediction rate for binary tasks.",
       ["model"], failure_title="Quality is uneven across sensitive groups", group="model",
       refs=["mlts-model-7"])
def _fair(a, s):
    ev = _model(a)
    _need(ev, "slices")
    if not s.data.sensitive:
        raise NotApplicable("no sensitive columns listed in [data]")
    return _gap_product(ev, ev.sensitive, s.tol("slice_gap"), "group")


def _gap_product(ev: ModelEval, rows, gap, noun):
    bad = [r for r in rows if r["gap"] > gap]
    unsure = [r for r in bad if r.get("could_be_chance")]
    items = [{"column": r["column"], "group": r["group"], "n": r["n"],
              "n_train": "–" if r["n_train"] is None else r["n_train"],
              "value": fmt(r["value"]), "range": _range(r), "rate": pct(r.get("positive_rate")),
              "flag": "⚠ maybe chance" if r in unsure else "⚠" if r in bad else ""} for r in rows]
    heads = [("column", "Column"), ("group", "Group"), ("n", "Test rows"),
             ("n_train", "Train rows"), ("value", ev.metric.name), ("range", "95% range")]
    if any("positive_rate" in r for r in rows):
        heads.append(("rate", "Predicted positive"))
    heads.append(("flag", ""))
    warnings = [f"{len(unsure)} of the {len(bad)} flagged could be chance: too few test rows "
                "to be sure."] if unsure else []
    if ev.metric.sign > 0 and ev.metric.name != "r2" and 0 < _need(ev, "value") <= gap:
        warnings.append(f"The overall score is no more than slice_gap ({gap}), so nothing here can "
                        "fail. Set a smaller slice_gap in the tolerances under [budget].")
    return Product(1.0 - len(bad) / max(len(rows), 1), "numeric",
                   f"{len(bad)} of {len(rows)} {noun}s more than {gap} worse than overall "
                   f"{fmt(ev.metric.show(ev.value))}", table(heads, items), warnings=warnings,
                   figure=_gap_figure(ev, rows, bad, gap, noun))


def _range(r: dict[str, Any]) -> str:
    return f"{fmt(r['low'])} to {fmt(r['high'])}" if "low" in r else "–"


def _ends(r: dict[str, Any]) -> dict[str, float]:
    return {k: r[k] for k in ("low", "high") if k in r}


def _gap_figure(ev: ModelEval, rows, bad, gap: float, noun: str) -> dict[str, Any] | None:
    if ev.value is None:
        return None
    overall, limit = ev.metric.sign * ev.value, ev.metric.sign * (ev.value - gap)
    names = [f"{r['column']} = {r['group']}" for r in bad]
    caption = (f"{' and '.join(names)} {'is' if len(bad) == 1 else 'are'} past the dashed limit, "
               f"{gap} worse than the model overall." if 0 < len(bad) <= 3 else
               f"{len(bad)} of {len(rows)} {noun}s are past the dashed limit, {gap} worse than the "
               "model overall.")
    if any("low" in r for r in rows):
        caption += " The bar is a 95% range."
    return dots(f"Quality in each {noun}, worst first", _axis(ev), caption,
                [{"label": f"{r['column']} = {r['group']}", "value": r["value"], **_ends(r),
                  "text": f"{fmt(r['value'])} (n = {r['n']:,})", "flag": r in bad}
                 for r in sorted(rows, key=lambda r: -r["gap"])],
                [(overall, f"overall {fmt(overall)}"), (limit, f"limit {fmt(limit)}")],
                base=overall)


@audit("feature-minimization", "Every feature earns its place",
       "MLTS Data 2 and 3 and Rule #22. Greedy backward elimination on a validation split "
       "carved from train (the latest 20% by time if there is a time column): features "
       "are tried weakest-first by permutation importance, each neutralized (set to its "
       "train median or mode), the model refit, and the feature counted removable if the "
       "validation metric stays within feature_drop of the full model. The chosen set is "
       "then confirmed once on test. The result is a smaller feature set that performs as "
       "well: fewer features to compute, serve, monitor and keep documented.",
       ["model"], failure_title="Some features can be removed without losing quality",
       group="model", refs=["mlts-data-2", "mlts-data-3", "rule-22"])
def _minimize(a, s):
    ev = _model(a)
    if not s.model.refit:
        raise NotApplicable("[model] refit = false")
    mz = _need(ev, "minimization")
    n, k = mz["n_features"], len(mz["removable"])
    m = ev.metric.name
    items = [{"feature": t["feature"], "importance": f"{t['val_importance']:.4f}",
              "without": fmt(t["value_without"]), "loss": f"{t['loss_vs_full']:+.4f}",
              "verdict": "removable" if t["dropped"] else "keep"} for t in mz["trail"]]
    disp = (f"{k} of {n} features removable (chosen on {mz['validation_rows']:,} validation "
            f"rows): test {m} {fmt(mz['full_value'])} → {fmt(mz['minimal_value'])} with "
            f"{n - k} features; tolerance {mz['tolerance']}")
    warnings = []
    if mz["exhausted"]:
        warnings.append("stopped at max_refits; later features were not tried")
    if k and not mz["holds_on_test"]:
        warnings.append(f"the smaller set loses {mz['test_loss']:.4f} {m} on test, more than "
                        f"the tolerance: treat the removable list as candidates, not a verdict")
    return Product(1.0 - k / max(n, 1), "numeric", disp,
                   table([("feature", "Feature"), ("importance", "Val. importance"),
                          ("without", f"Val. {m} without"), ("loss", "Cumulative loss"),
                          ("verdict", "Verdict")], items), warnings=warnings,
                   figure=dots(
                       "Quality lost as features are taken away, one after another",
                       f"{m} lost on validation, with every removable feature above it gone too. "
                       "Below zero, quality rose",
                       f"The {k} marked ▲ could go: quality stays within the tolerance without "
                       "them. Taking away any of the others costs more." if k else "Taking away any feature costs more than the tolerance.",
                       [{"label": t["feature"], "value": t["loss_vs_full"],
                         "text": f"{t['loss_vs_full']:+.4f}", "flag": t["dropped"]}
                        for t in mz["trail"]],
                       [(mz["tolerance"], f"tolerance {mz['tolerance']}")], base=0.0))


def _explanation(ev: ModelEval) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
    """The measurement, its features or groups of them, and an average one's share."""
    x = _need(ev, "explanation")
    if x is None:
        raise NotApplicable("this project doesn't explain its model. Set [model] explain = true "
                            "to check its SHAP importance anyway")
    groups = [{**g, "name": _group_name(g["features"])} for g in x["groups"]]
    return x, groups, 1 / len(groups)


def _group_name(features: list[str]) -> str:
    more = f" + {len(features) - 3} more" if len(features) > 3 else ""
    return " + ".join(features[:3]) + more


@audit("related-features", "No important features stand in for each other",
       "Features that predict each other share the credit in SHAP and similar explanations, so "
       "each one looks less important than it is. plumb predicts each feature from each other "
       "one alone, and groups those that manage it with an R² of related_features or more. "
       "A group counts when its share of the importance is above average.",
       ["model"], failure_title="Important features stand in for each other", group="model",
       refs=["related-features-explained-together"])
def _related(a, s):
    x, groups, average = _explanation(_model(a))
    linked = [g for g in groups if len(g["features"]) > 1]
    bad = [g for g in linked if g["share"] >= average]
    if not linked:
        return Product(1.0, "binary", f"no features predict each other (R² ≥ {x['related']})")
    items = [{"features": g["name"], "together": f"{g['share']:.1%}",
              "alone": ", ".join(f"{f} {v:.1%}" for f, v in g["alone"].items()),
              "flag": "⚠" if g in bad else ""} for g in linked]
    rows = []
    for g in bad:
        rows.append({"label": "together", "value": g["share"], "text": f"{g['share']:.1%}",
                     "flag": True})
        rows += [{"label": f, "value": v, "text": f"{v:.1%}", "flag": False}
                 for f, v in sorted(g["alone"].items(), key=lambda t: -t[1])]
    disp = f"{len(bad)} of {len(linked)} groups of related features matter to the model"
    figure = None
    if bad:
        top = bad[0]
        most = max(top["alone"].values())
        figure = dots("What related features are credited with, together and alone",
                      "Share of the model's SHAP importance",
                      f"{top['name']} are worth {top['share']:.0%} together, but none of them "
                      f"shows more than {most:.0%} alone.", rows, base=0.0)
    return Product(0.0 if bad else 1.0, "binary", disp,
                   table([("features", "Features"), ("together", "Together"),
                          ("alone", "Alone"), ("flag", "")], items), figure=figure)


@audit("explanation-stability", "The model's reasons hold up when it is retrained",
       "plumb refits the model on resampled training rows and works out each feature's share of "
       "the SHAP importance again, on the same test rows. A feature that matters more than "
       "average fails if its share grows or shrinks more than explanation_change times over. "
       "Related features count as one. With [model] alert_budget set, the rows are the ones the "
       "model would flag.",
       ["model"], failure_title="The model's reasons change when it is retrained", group="model",
       refs=["explanations-hold-up"])
def _stability(a, s):
    ev = _model(a)
    x, groups, average = _explanation(ev)
    if not x["refits"]:
        raise NotApplicable("[model] refit = false")
    most = s.tol("explanation_change")
    matter = [g for g in groups if g["high"] >= average]
    moved = [g for g in matter if g["high"] > most * g["share"] or g["low"] * most < g["share"]]
    dummy = ev.baselines.get("dummy")
    guessing = ev.value is not None and dummy is not None and ev.value <= dummy
    warnings = ["The model does no better than guessing on test data, so its reasons say "
                "little about the real world. Improve the model first."] if guessing else []

    def places(g):
        lo, hi = g["best_place"], g["worst_place"]
        return str(lo) if lo == hi else f"{lo} to {hi}"

    items = [{"feature": g["name"], "share": f"{g['share']:.1%}",
              "range": f"{g['low']:.1%} to {g['high']:.1%}", "place": places(g),
              "flag": "⚠" if g in moved else ""} for g in groups]
    steady = [g["name"] for g in matter if g not in moved]
    caption = (f"The bar is the range over the saved model and {x['refits']} retrained ones. " + (
        f"{len(moved)} of the {len(matter)} that matter most moved too far to rely on."
        if moved else f"All {len(steady)} that matter most stay in about the same place."))
    return Product(0.0 if guessing else 1 - len(moved) / max(len(matter), 1), "numeric",
                   f"{len(moved)} of {len(matter)} important features changed more than "
                   f"{most:g}× over {x['refits']} retrained models",
                   table([("feature", "Feature"), ("share", "Importance"), ("range", "Range"),
                          ("place", "Place"), ("flag", "")], items), warnings=warnings,
                   figure=dots("How much each feature drives the predictions, retrained",
                               "Share of the model's SHAP importance", caption,
                               [{"label": g["name"], "value": g["share"], "low": g["low"],
                                 "high": g["high"], "text": f"{g['share']:.1%}",
                                 "flag": g in moved} for g in groups], base=0.0))


@audit("row-reasons", "The top reason for a prediction holds up when the model is retrained",
       "When people act on a prediction, they are often told the main reason for it. For each row "
       "plumb explains, it checks how often the feature with the most SHAP credit is still the "
       "top one after retraining on resampled rows. With [model] alert_budget set, the rows are "
       "the ones the model would flag, and the reason is what raised the score most. Fails if "
       "fewer than reason_kept of the reasons stay the same. Related features count as one.",
       ["model"], failure_title="The top reason for a prediction changes when the model is "
       "retrained", group="model", refs=["explanations-hold-up"])
def _row_reasons(a, s):
    x, _, _ = _explanation(_model(a))
    if not x["refits"]:
        raise NotApplicable("[model] refit = false")
    least, rows = s.tol("reason_kept"), "flagged rows" if x["flagged"] else "test rows"
    reasons = [{**r, "name": _group_name(r["features"])} for r in x["reasons"]]
    items = [{"reason": r["name"], "rows": r["rows"], "kept": f"{r['kept']:.0%}",
              "flag": "⚠" if r["kept"] < least else ""} for r in reasons]
    ok = x["kept"] >= least
    warnings = [] if x["flagged"] else [
        "These are ordinary test rows. Set [model] alert_budget to explain the ones the model "
        "would flag."]
    return Product(1.0 if ok else 0.0, "binary",
                   f"{x['kept']:.0%} of {x['rows']} {rows} keep their top reason on a retrained "
                   f"model; {x['always_kept']:.0%} keep it on all {x['refits']}",
                   table([("reason", "Top reason"), ("rows", "Rows"), ("kept", "Kept"),
                          ("flag", "")], items), warnings=warnings,
                   figure=dots(f"How often each top reason survives retraining, on {rows}",
                               "Share of retrained models that give the same row the same reason",
                               f"Overall, {x['kept']:.0%} of the reasons stay the same.",
                               [{"label": f"{r['name']} ({r['rows']} {'row' if r['rows'] == 1 else 'rows'})", "value": r["kept"],
                                 "text": f"{r['kept']:.0%}", "flag": r["kept"] < least}
                                for r in reasons], [(least, f"limit {least:.0%}")], base=0.0))


@audit("training-reproducible", "Training is reproducible",
       "MLTS Infra 1. plumb refits a clone of the model twice on the same data and checks "
       "the predictions match, then checks the refit's metric is within repro_metric_tol "
       "of the saved artifact's.",
       ["model"], failure_title="Training is not reproducible", group="model",
       refs=["mlts-infra-1"])
def _repro(a, s):
    ev = _model(a)
    if not s.model.refit:
        raise NotApplicable("[model] refit = false")
    r = _need(ev, "reproducibility")
    close = abs(r["refit_score"] - _need(ev, "value")) <= s.tol("repro_metric_tol")
    parts = ["two refits identical" if r["identical_refits"] else "two refits DIFFER",
             f"artifact {fmt(r['artifact_value'])} vs refit {fmt(r['refit_value'])}"]
    warnings = []
    if ev.refit_params and "defaults" in ev.refit_params:
        warnings.append(f"Refits used {ev.refit_params}, so the refit can differ from the "
                        "artifact for that reason alone. Set [model] params in plumb.toml.")
    return Product(1.0 if r["identical_refits"] and close else 0.0, "binary", " · ".join(parts),
                   warnings=warnings)


@audit("finite-predictions", "Predictions are numerically stable",
       "MLTS Monitor 5: no NaN or infinite outputs on the test set.",
       ["model"], failure_title="Predictions contain NaN or infinity", group="model",
       refs=["mlts-monitor-5"])
def _finite(a, s):
    ev = _model(a)
    finite = _need(ev, "finite")
    bad = finite["non_finite"]
    return Product(0.0 if bad else 1.0, "binary",
                   f"{bad} of {finite['values']:,} outputs not finite" if bad else "")


@audit("staleness-curve", "Quality over time within the test window",
       "MLTS Model 4 (know what an old model costs you) and Rule #8. The primary metric "
       "on each quarter of the test period: a downward slope is how fast this model goes "
       "stale.",
       ["model"], group="model", refs=["mlts-model-4", "rule-8"])
def _stale(a, s):
    ev = _model(a)
    _need(ev, "staleness")
    if ev.staleness is None:
        raise NotApplicable("no time_column in [data]")
    vals = [r["value"] for r in ev.staleness]
    items = [{**r, "from": r["from"][:10], "to": r["to"][:10], "value": fmt(r["value"])}
             for r in ev.staleness]
    return Product(None, "informative",
                   f"{ev.metric.name} by test quarter: " + " → ".join(fmt(v) for v in vals),
                   table([("bucket", "Quarter"), ("from", "From"), ("to", "To"), ("n", "Rows"),
                          ("value", ev.metric.name)], items))


@audit("bad-dates", "No single date drags the score down",
       "A falling score can come from a few unusual dates, such as a holiday or a day of broken "
       "data, and not from an ageing model. plumb adds up what each date's rows take from the "
       "score of their quarter of the test period. It names a date when that is more than chance "
       "and other dates explain, and the quarter without it has at least date_effect less error. "
       "Then it scores the quarter again without the named dates.",
       ["model"], failure_title="A few dates drag the score down", group="model",
       refs=["mlts-model-4"])
def _bad_dates(a, s):
    ev = _model(a)
    x = _need(ev, "dates")
    if x is None:
        raise NotApplicable("no time_column in [data]")
    if not x["checked"]:
        raise NotApplicable("no part of the test period could be scored on its own")
    m = ev.metric.name
    if not x["found"]:
        return Product(1.0, "binary", f"none of {x['checked']} dates stands out")
    items = [{"date": r["date"], "quarter": r["quarter"], "n": r["n"], "with": fmt(r["with"]),
              "without": fmt(r["without"])} for r in x["found"]]
    q = max(x["quarters"], key=lambda q: abs(q["without"] - q["with"]))
    names = " and ".join(q["dates"]) if len(q["dates"]) < 3 else f"{len(q['dates'])} dates"
    return Product(0.0, "binary",
                   f"{len(x['found'])} of {x['checked']} dates. Without {names}, quarter "
                   f"{q['quarter']}'s {m} goes from {fmt(q['with'])} to {fmt(q['without'])}",
                   table([("date", "Date"), ("quarter", "Quarter"), ("n", "Rows"),
                          ("with", f"{m} of the quarter"), ("without", "Without this date")], items),
                   figure=dots("The score of the quarter with and without each date", _axis(ev),
                               "The open dot is the quarter's score as it is, and the filled one "
                               "is its score without that date.",
                               [{"label": r["date"], "value": r["without"], "was": r["with"],
                                 "text": f"{fmt(r['with'])} → {fmt(r['without'])}", "flag": True}
                                for r in x["found"]]))


@audit("time-or-overfitting", "Why test scores are lower than training scores",
       "Two things lower a score on later data: overfitting, and a world that has changed. plumb "
       "trains the model again on 80% of the training rows. What it loses on the other 20%, from "
       "the same period, is overfitting. What it loses beyond that on the test rows, which are "
       "later, is change over time. Rows that share id_columns stay together.",
       ["model"], group="model", refs=["mlts-model-4"])
def _time_or_fit(a, s):
    ev = _model(a)
    if not s.model.refit:
        raise NotApplicable("[model] refit = false")
    if a["data"].temporal is None:
        raise NotApplicable("no time_column in [data]")
    x = _need(ev, "change")
    if x is None:
        raise NotApplicable("the test rows aren't later than the training rows")
    same, later = x["same_period"], x["later"]
    fit, time = x["overfitting"], x["time"]
    sure = x["time_margin"] is None or abs(time) > x["time_margin"]
    biggest = max(fit, time)
    if biggest < s.tol("slice_gap"):
        why = "Neither costs much."
    elif fit >= time:
        why = "Most of the loss is overfitting: more regularization or more data should help."
    elif sure:
        why = "Most of the loss is change over time: newer data or more frequent retraining " \
              "should help."
    else:
        why = "Most of the loss is between the two periods, but it could be chance."
    chance = "" if sure else ", which could be chance"
    steps = [("rows it learned from", {"value": x["seen"]}), ("other rows, same period", same),
             ("test rows, later", later)]
    return Product(None, "informative",
                   f"{ev.metric.name} lost to overfitting {fmt(fit)} · to time {fmt(time)}{chance}",
                   table([("rows", "Rows"), ("value", ev.metric.name), ("range", "95% range")],
                         [{"rows": k, "value": fmt(v["value"]), "range": _range(v)}
                          for k, v in steps]),
                   figure=dots("The same model on three sets of rows", _axis(ev), why,
                               [{"label": k, "value": v["value"], **_ends(v),
                                 "text": fmt(v["value"]), "flag": False} for k, v in steps]))


@audit("prediction-latency", "Prediction latency",
       "MLTS Monitor 6. Batch and single-row prediction time on this machine. "
       "Informative unless the budget sets latency_ms_per_row.",
       ["model"], failure_title="Prediction is slower than budget", group="model",
       refs=["mlts-monitor-6"])
def _latency(a, s):
    ev = _model(a)
    lat, cap = _need(ev, "latency"), s.tol("latency_ms_per_row")
    disp = (f"{lat['batch_ms_per_row']:.3f} ms/row batched · "
            f"{lat['single_row_ms_p50']:.2f} ms single row (p50)")
    if cap is None:
        return Product(None, "informative", disp)
    return Product(1.0 if lat["batch_ms_per_row"] <= cap else 0.0, "binary",
                   disp + f" · budget {cap} ms/row")


@audit("model-delta", "The new model is no worse than the previous one",
       "Rule #24 (measure the delta between models) and MLTS Monitor 7. Compares the "
       "metric to [model] previous and reports how often the two disagree.",
       ["model"], failure_title="The new model is worse than the previous one",
       group="model", refs=["rule-24", "mlts-monitor-7"])
def _delta(a, s):
    ev = _model(a)
    if not s.model.previous:
        raise NotApplicable("no [model] previous configured")
    _need(ev, "value")  # the delta is against this model's own score
    p = _need(ev, "previous")
    worse = -p["delta"] > s.tol("regression_tol")
    return Product(0.0 if worse else 1.0, "binary",
                   f"{ev.metric.name} {fmt(p['value'])} → {fmt(ev.metric.show(ev.value))} · "
                   f"predictions differ on {p['disagreement']:.1%}")


# ---------------------------------------------------------------- code checks


@audit("ds-lint", "Data-science lint is clean",
       "ruff with pandas-vet (PD) and NumPy (NPY) rules added to the project's own "
       "config, plus pyflakes and bugbear. Scored on findings per 1,000 lines.",
       ["lint", "code"], failure_title="Data-science lint findings", group="code")
def _lint(a, s):
    lint, code = a["lint"], a["code"]
    # Small projects are scored per 1,000 lines anyway, so 3 findings in 40 lines
    # is not "75 per kloc".
    per_k = len(lint.findings) / max(code.loc, 1000) * 1000
    zero = s.tol("lint_per_kloc_zero")
    items = [{"code": c, "count": n} for c, n in list(lint.by_code.items())[:12]]
    return Product(max(0.0, 1 - per_k / zero), "numeric",
                   f"{len(lint.findings)} findings ({lint.ds_findings} pandas/NumPy) in "
                   f"{code.loc:,} lines",
                   table([("code", "Rule"), ("count", "Findings")], items) if items else None)


@audit("data-in-git", "Data and model files stay out of git",
       "MLTS Data 5. Data committed to git is copied to every clone and lives in history "
       "forever, beyond any access control. Small test fixtures (under 1 MB) are listed "
       "but allowed.",
       ["git", "repo"], failure_title="Data or model files are committed to git", group="code",
       refs=["mlts-data-5"])
def _data_in_git(a, s):
    git = a["git"]
    if not git.is_repo:
        raise NotApplicable("not a git repository")
    root = a["repo"].root
    sizes = {f: (root / f).stat().st_size if (root / f).exists() else 0 for f in git.tracked_data}
    # Largest first, so the flagged ones lead the table.
    rows = [{"file": f, "mb": round(size / 1e6, 2), "flag": "⚠" if size > 1e6 else ""}
            for f, size in sorted(sizes.items(), key=lambda x: -x[1])]
    big = [r for r in rows if r["flag"]]
    return Product(0.0 if big else 1.0, "binary",
                   f"{len(big)} file(s) over 1 MB tracked" if big else
                   (f"{len(rows)} small fixture(s) tracked" if rows else ""),
                   table([("file", "File"), ("mb", "MB"), ("flag", "")],
                         rows[:max(15, len(big))]) if rows else None)
