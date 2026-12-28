"""What to do about a report's findings, most important first.

Scores say how a project is doing; this says what to do next. Every failing check
becomes one action, in the order below, grouped by what is at stake. The HTML and
Markdown reports, the terminal and ``report.json`` all show this same list.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from plumb import review

PASS = 0.9  # as in the rest of the report
SHOWN = 5  # names listed per action

# group: (heading, the same as a count in the headline, why it matters)
GROUPS = {
    "first": ("Fix first", "to fix first", "Until these are fixed, the model's scores can't be trusted."),
    "unchecked": ("Not checked", "not checked", "plumb couldn't measure these, so it may have missed problems."),
    "next": ("Fix before release", "to fix before release",
             "These can hurt the people who rely on the model, or let a bad one through."),
    "later": ("Worth improving", "worth improving", "Useful, but not urgent."),
}


@dataclass(frozen=True)
class Fix:
    group: str
    do: str
    title: str | None = None  # for rules, whose own title is a heading and not a problem


# In order of importance within each group.
FIXES: dict[str, Fix] = {
    "single-feature-leakage": Fix(
        "first", "Check when each of these columns is filled in. If that is only after the "
        "outcome is known, remove it and retrain."),
    "preprocessing-before-split": Fix(
        "first", "Split first, then fit the preprocessor on the training rows only. Keeping it "
        "in a scikit-learn Pipeline with the model does this for you."),
    "train-test-overlap": Fix(
        "first", "Drop the test rows that are also in train, then score the model again."),
    "temporal-split": Fix(
        "first", "Split by date: train on the earlier rows and test on the later ones."),
    "finite-predictions": Fix(
        "first", "Find the test rows that give these outputs, and fix the missing or extreme "
        "inputs behind them."),
    "pii-columns": Fix(
        "next", "Remove the columns the model doesn't need, and limit who can read the rest."),
    "data-in-git": Fix(
        "next", "Move these files to storage with access control. If they hold private data, "
        "remove them from the git history too."),
    "pipeline-gates-deploy": Fix(
        "next", "Put these steps inside a dsl.If that reads the evaluation step's output."),
    "model-delta": Fix(
        "next", "Find out why this model scores lower before it replaces the previous one."),
    "beats-baselines": Fix(
        "next", "Use the simpler model, unless this one has a benefit the score doesn't show."),
    "fairness-gap": Fix(
        "next", "Find out why these groups score lower: too few training rows, worse data or "
        "missing features."),
    "slice-quality": Fix(
        "next", "Check these groups for too few training rows, worse data or missing features."),
    "bad-dates": Fix(
        "next", "Look at these dates: a holiday, an outage, late labels or a broken feed. Fix the "
        "data, or tell the model about them, before you blame the model's age."),
    "schema-conformance": Fix(
        "next", "Fix these columns at the source. If the new values are right, retrain on data "
        "that has them."),
    "null-rate-shift": Fix(
        "next", "Find what changed in the source or join that fills these columns."),
    "feature-drift": Fix(
        "next", "Find out whether these inputs really changed or are being computed "
        "differently, then retrain or fix the difference."),
    "pipeline-validates-data": Fix(
        "next", "Add a step that checks the training data before these steps run."),
    "rule-9": Fix(
        "next", "Make the training run stop, without saving, when the model scores too low.",
        "No quality check found before the model is saved"),
    "training-reproducible": Fix(
        "next", "Set the random seed in the model and the training code, then save the model "
        "again."),
    "explanation-stability": Fix(
        "next", "Don't give these features as reasons on their own. Show each one's range too, "
        "or settle it with more training data."),
    "row-reasons": Fix(
        "next", "Don't show one top reason per row. Show the top few together, or settle it with "
        "more training data."),
    "underfitting": Fix(
        "next", "Check that the features hold something about the label, that the labels line up "
        "with the right rows, and that training ran long enough."),
    "rare-classes": Fix(
        "next", "Judge the model by balanced_accuracy, f1_macro or, for two classes, "
        "average_precision: set [model] metric."),
    "uneven-folds": Fix(
        "next", "Look at what sets those rows apart: another source, a broken field or a few "
        "extreme values. Quote the spread with the score."),
    "prediction-latency": Fix(
        "next", "Make the model smaller, or raise latency_ms_per_row if this speed is fine."),
    "rule-32": Fix(
        "later", "Move the feature code into one module that training and serving both import.",
        "No feature code found that training and serving share"),
    "rule-29": Fix(
        "later", "Log the features the serving code used for each prediction.",
        "No logging of serving features found"),
    "rule-2": Fix(
        "later", "Set [model] metric in plumb.toml, and log that metric on every run.",
        "No main metric found"),
    "rule-5": Fix(
        "later", "Test the data loading and feature code without training a model.",
        "No tests found for the code around the model"),
    "duplicate-rows": Fix(
        "later", "Drop the repeats, unless they are separate events that happen to match."),
    "degenerate-features": Fix("later", "Drop these columns from the features and retrain."),
    "feature-minimization": Fix(
        "later", "Try training without these features. Each one costs work to compute, serve "
        "and watch."),
    "overfitting": Fix(
        "later", "Compare a more limited model, such as shallower trees or stronger "
        "regularization, by its score on validation data. Keep this one if it still wins."),
    "strong-baseline": Fix(
        "later", "Try gradient boosting, or find out what it picks up that your model can't, "
        "such as curves and features that work together."),
    "slower-than-baseline": Fix(
        "later", "Use the linear model, or a smaller version of this one."),
    "search-edge": Fix(
        "later", "Search again with a range that goes past these values."),
    "search-gaps": Fix("later", "Add these settings to the search."),
    "default-settings": Fix(
        "later", "Try other values on validation data. If the defaults won, ignore this check."),
    "dominant-feature": Fix(
        "later", "Check that this feature is known when you predict. If it is, see whether the "
        "others are worth keeping."),
    "correlated-features": Fix(
        "later", "Try keeping one of each pair, and don't read their coefficients or importance "
        "one at a time."),
    "coefficient-scale": Fix(
        "later", "To compare coefficients, put a StandardScaler in front of the model. To read "
        "one in its own units, leave it as it is."),
    "impurity-importance": Fix(
        "later", "Use scikit-learn's permutation_importance on test data instead."),
    "related-features": Fix(
        "later", "When you explain the model, add up the importance of these features, or keep "
        "only one of them."),
    "rule-11": Fix(
        "later", "Write down what each feature means, for example in docs/features.md, and name "
        "an owner in CODEOWNERS.", "No feature documentation found"),
    "pipeline-pinned-images": Fix(
        "later", "Refer to each image by digest (name@sha256:…) and not by tag."),
    "ds-lint": Fix("later", "Run ruff with the pandas and NumPy rules on: "
                   "ruff check --extend-select PD,NPY,F,B ."),
}

# The names to show from a check's details table: which rows are the problem, and their name.
Row = dict[str, Any]
NAMES: dict[str, tuple[Callable[[Row], Any], Callable[[Row], str]]] = {
    "preprocessing-before-split": (lambda r: True, lambda r: r["where"]),
    "schema-conformance": (lambda r: r["flag"], lambda r: r["column"]),
    "feature-drift": (lambda r: r["flag"], lambda r: r["feature"]),
    "null-rate-shift": (lambda r: True, lambda r: r["feature"]),
    "slice-quality": (lambda r: r["flag"], lambda r: f"{r['column']} = {r['group']}"),
    "fairness-gap": (lambda r: r["flag"], lambda r: f"{r['column']} = {r['group']}"),
    "degenerate-features": (lambda r: True, lambda r: r["feature"]),
    "feature-minimization": (lambda r: r["verdict"] == "removable", lambda r: r["feature"]),
    "related-features": (lambda r: r["flag"], lambda r: r["features"]),
    "explanation-stability": (lambda r: r["flag"], lambda r: r["feature"]),
    "row-reasons": (lambda r: r["flag"], lambda r: r["reason"]),
    "uneven-folds": (lambda r: r["flag"], lambda r: r["where"]),
    "rare-classes": (lambda r: True, lambda r: r["class"]),
    "dominant-feature": (lambda r: True, lambda r: r["feature"]),
    "correlated-features": (lambda r: True, lambda r: f"{r['a']} and {r['b']}"),
    "bad-dates": (lambda r: True, lambda r: r["date"]),
    "data-in-git": (lambda r: r["flag"], lambda r: r["file"]),
    "pipeline-validates-data": (lambda r: r["validated_by"] == "–",
                                lambda r: f"{r['pipeline']}/{r['step']}"),
    "pipeline-gates-deploy": (lambda r: r["status"] != "gated",
                              lambda r: f"{r['pipeline']}/{r['step']}"),
    "pipeline-pinned-images": (lambda r: r["pin"] != "digest", lambda r: r["image"]),
}


def _names(audit: dict[str, Any]) -> list[str]:
    if audit["id"] not in NAMES or not audit["details"]:
        return []
    is_problem, name = NAMES[audit["id"]]
    found = list(dict.fromkeys(name(r) for r in audit["details"]["items"] if is_problem(r)))
    return found


def _action(group: str, title: str, do: str, found: str = "", *, names=(), notes=(),
            audits=(), blocks=False, code=None) -> dict[str, Any]:
    return {"group": group, "code": code, "title": title, "found": found, "do": do, "where": list(names)[:SHOWN],
            "more": len(names) > SHOWN,
            "notes": list(notes), "audits": list(audits), "failsBudget": blocks}


def _unchecked(lhr: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    data, model = lhr["configSettings"]["data"], lhr["configSettings"]["model"]
    if not (data["train"] and data["test"] and data["label"]):
        out.append(_action("unchecked", "Your data and model weren't checked",
                           "Name the train and test files, the label and the model in plumb.toml. "
                           "plumb init writes a starter file."))
    elif not model["path"]:
        out.append(_action("unchecked", "Your model wasn't checked",
                           "Add the saved model's path under [model] in plumb.toml."))
    # One broken file stops many checks, so checks that failed for one reason are one action.
    failed: dict[str, list[str]] = {}
    for a in lhr["audits"].values():
        if a["scoreDisplayMode"] == "error":
            failed.setdefault(a["explanation"] or "unknown error", []).append(a["id"])
    for why, ids in failed.items():
        title = (f"{len(ids)} checks couldn't run" if len(ids) > 1 else
                 f"Couldn't run: {lhr['audits'][ids[0]]['title']}")
        out.append(_action("unchecked", title, "Fix this error and run plumb again.", why,
                           audits=ids))
    return out


def collect(lhr: dict[str, Any]) -> list[dict[str, Any]]:
    """The report's ``actions``: what to do, most important first."""
    blocking = {r["assertion"].removeprefix("audits.")
                for r in (lhr.get("budget") or {}).get("assertions", ())
                if not r["passed"] and r["level"] == "error"}
    out = _unchecked(lhr)
    # A check missing from FIXES still shows, so that a new one can't fail unseen.
    for aid in [*FIXES, *(a for a in lhr["audits"] if a not in FIXES)]:
        a = lhr["audits"].get(aid)
        if (a is None or a["kind"] == "practice" or a["score"] is None or a["score"] >= PASS
                or a["scoreDisplayMode"] not in ("binary", "numeric")):
            continue
        fix = FIXES.get(aid, Fix("next", "See the details below."))
        found = "" if fix.title else a["displayValue"]
        out.append(_action(fix.group, fix.title or a["title"], fix.do, found, names=_names(a),
                           notes=a["warnings"], audits=[aid], blocks=aid in blocking,
                           code=a.get("code")))
    order = list(GROUPS)
    return sorted(out, key=lambda x: order.index(x["group"]))


def grouped(lhr: dict[str, Any]) -> list[tuple[str, str, str, list[dict[str, Any]]]]:
    """(group, heading, why it matters, actions) for each group that has any."""
    out = []
    for group, (heading, _, why) in GROUPS.items():
        actions = [a for a in lhr["actions"] if a["group"] == group]
        if group == "first" and any(a["group"] in ("next", "later") for a in lhr["actions"]):
            why += " Then run plumb again: the other results may change."
        if actions:
            out.append((group, heading, why, actions))
    return out


def headline(lhr: dict[str, Any]) -> str:
    counts = [f"{len(todo)} {GROUPS[group][1]}" for group, _, _, todo in grouped(lhr)]
    return " · ".join(counts) if counts else "Nothing to fix: every check that ran passed."


def score_step(lhr: dict[str, Any]) -> str | None:
    """How to raise the ML Test Score: it is the weakest section's points, so start there."""
    m = lhr["mlTestScore"]
    missing = {s: m["sections"][s]["levels"]["none"] for s in m["weakest"]}
    parts = [f"{lhr['categories'][f'mlts-{s}']['title']} ({n} of 7 tests not in place)"
             for s, n in missing.items() if n]
    if not parts:
        return None
    return f"To raise the ML Test Score from {m['score']:g}, start with {' and '.join(parts)}."


def question_step(lhr: dict[str, Any]) -> str | None:
    r = lhr["review"]
    if r["answered"] == r["total"]:
        return None
    return f"Questions only you can answer: {review.summary(r)}."
