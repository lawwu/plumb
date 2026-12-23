"""The action list: what a report says to do, in what order, and the figures that go with it."""

from __future__ import annotations

import re

import pytest

from plumb import actions
from plumb.audits import REGISTRY
from plumb.audits.base import dots, share, spans
from plumb.report import figures, html, markdown

NEVER_FAIL = {"alert-budget", "time-or-overfitting", "model-loads", "staleness-curve", "pipeline-caching"}  # error or informative only


def audit(aid: str, score: float | None = 0.0, mode: str = "binary", **more) -> dict:
    a = REGISTRY[aid]
    return {"id": aid, "kind": a.kind, "title": a.failure_title or a.title, "score": score,
            "scoreDisplayMode": mode, "displayValue": "found", "details": None, "figure": None,
            "warnings": [], "explanation": None, **more}


def report(*audits: dict, budget: dict | None = None, data=True, model=True) -> dict:
    lhr = {"audits": {a["id"]: a for a in audits}, "budget": budget,
           "configSettings": {"data": dict.fromkeys(("train", "test", "label"), data and "x"),
                              "model": {"path": model and "m"}}}
    lhr["actions"] = actions.collect(lhr)
    return lhr


def ids(lhr: dict) -> list[str]:
    return [a["audits"][0] for a in lhr["actions"]]


def test_every_check_that_can_fail_says_what_to_do():
    checks = {aid for aid, a in REGISTRY.items() if a.kind != "practice"}
    assert checks - NEVER_FAIL == set(actions.FIXES)


def test_what_makes_scores_untrustworthy_comes_first():
    lhr = report(audit("ds-lint", 0.2, "numeric"), audit("pii-columns"),
                 audit("temporal-split"), audit("single-feature-leakage"))
    assert ids(lhr) == ["single-feature-leakage", "temporal-split", "pii-columns", "ds-lint"]
    assert actions.headline(lhr) == ("2 to fix first · 1 to fix before release · "
                                     "1 worth improving")


def test_passing_and_unscored_checks_are_not_actions():
    lhr = report(audit("pii-columns", 1.0), audit("slice-quality", 0.95, "numeric"),
                 audit("temporal-split", None, "notApplicable"))
    assert lhr["actions"] == []
    assert actions.headline(lhr).startswith("Nothing to fix")


def test_checks_that_failed_for_one_reason_are_one_action():
    broken = [audit(a, None, "error", explanation="model gatherer failed: no such file")
              for a in ("model-loads", "beats-baselines")]
    (only,) = report(*broken)["actions"]
    assert (only["group"], only["title"]) == ("unchecked", "2 checks couldn't run")
    assert "no such file" in only["found"]


@pytest.mark.parametrize(("data", "model", "title"), [
    (False, False, "Your data and model weren't checked"),
    (True, False, "Your model wasn't checked")])
def test_an_audit_of_code_alone_says_so(data, model, title):
    assert [a["title"] for a in report(data=data, model=model)["actions"]] == [title]


def test_an_action_names_the_problem_rows_only():
    details = {"items": [{"column": "plan", "group": f"g{i}", "flag": "⚠" if i else ""}
                         for i in range(8)]}
    (a,) = report(audit("slice-quality", 0.1, "numeric", details=details))["actions"]
    assert a["where"] == [f"plan = g{i}" for i in range(1, 6)] and a["more"]


def test_an_action_that_fails_the_budget_is_marked():
    budget = {"assertions": [
        {"assertion": "audits.pii-columns", "passed": False, "level": "error"},
        {"assertion": "audits.ds-lint", "passed": False, "level": "warn"}]}
    lhr = report(audit("pii-columns"), audit("ds-lint"), budget=budget)
    assert [a["failsBudget"] for a in lhr["actions"]] == [True, False]


def left(page: str, kind: str) -> list[float]:
    return [float(x) for x in re.findall(rf'class="{kind}[^"]*" style="left:([\d.]+)%', page)]


def test_dots_sit_where_their_values_are():
    f = dots("t", "axis", "c", [{"label": "<a>", "value": v, "text": str(v), "flag": v == 1}
                                for v in (0.0, 0.5, 1.0)], [(0.5, "limit")], base=0.0)
    page = figures.render(f)
    low, middle, high = left(page, "dot")
    assert low == 0 and high > 90 and middle == pytest.approx(high / 2, abs=0.01)
    assert left(page, "lim") == [middle] * 3
    assert "&lt;a&gt;" in page and page.count("▲") == 1


def test_a_figure_skips_values_that_are_not_numbers():
    row = {"label": "a", "text": "", "flag": False}
    assert dots("t", "", "c", [{**row, "value": float("nan")}]) is None
    f = dots("t", "", "c", [{**row, "value": 1.0}, {**row, "value": float("inf")}])
    assert f is not None and len(f["rows"]) == 1


def test_periods_and_shares_are_to_scale():
    f = spans("t", "c", [{"label": "train", "start": "2025-01-01", "end": "2025-01-11"},
                         {"label": "test", "start": "2025-01-06", "end": "2025-01-21"}],
              ("2025-01-06", "2025-01-11"))
    page = figures.render(f)
    assert 'class="bar" style="left:0.00%;width:50.00%"' in page
    assert 'class="zone" style="left:25.00%;width:25.00%"' in page
    assert figures.render(share("t", "c", 0.12)).count('class="bad"') == 12
    assert figures.render(share("t", "c", 0.001)).count('class="bad"') == 1


def test_all_reports_lead_with_the_actions(tmp_path):
    """On a small project with a leak: the leak, its fix and its figure come before the scores."""
    import numpy as np
    import pandas as pd

    from plumb import config, runner

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    df = pd.DataFrame({"leak": y + rng.normal(0, 0.01, 400), "noise": rng.normal(size=400), "y": y})
    df[:300].to_csv(tmp_path / "train.csv", index=False)
    df[300:].to_csv(tmp_path / "test.csv", index=False)
    (tmp_path / "plumb.toml").write_text(
        '[data]\ntrain = "train.csv"\ntest = "test.csv"\nlabel = "y"\n')
    lhr = runner.run(config.load(tmp_path))
    assert lhr["actions"][0]["audits"] == ["single-feature-leakage"]
    for page, scores in ((html.render(lhr), "<h2>Scores</h2>"), (markdown.render(lhr), "## Scores")):
        top = page[:page.index(scores)]
        assert actions.FIXES["single-feature-leakage"].do in top
        assert "Your model wasn" in top
    assert '<figure class="fig">' in html.render(lhr).split("<h2>Scores</h2>")[0]
