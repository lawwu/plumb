"""Gather, audit, score: produce the report object (Lighthouse's LHR, here a "PLR").

Order matters in one place: checks run before practice audits, because a
practice earns credit when plumb's own check executed its test.
"""

from __future__ import annotations

import time
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any

from plumb import __version__, actions, budget, review, rubric, scoring
from plumb.audits import REGISTRY
from plumb.categories import CATEGORIES, GROUPS
from plumb.config import Settings
from plumb.gatherers.base import GatherError
from plumb.gatherers.code import CodeGatherer
from plumb.gatherers.data import DataGatherer
from plumb.gatherers.lint import LintGatherer
from plumb.gatherers.model import ModelGatherer
from plumb.gatherers.pipeline import PipelineGatherer
from plumb.gatherers.repo import GitGatherer, RepoGatherer

GATHERERS = [RepoGatherer(), GitGatherer(), CodeGatherer(), LintGatherer(), PipelineGatherer(),
             DataGatherer(), ModelGatherer()]


def _rel(settings: Settings, p) -> str | None:
    if p is None:
        return None
    try:
        return str(p.relative_to(settings.root))
    except ValueError:
        return str(p)


def run(settings: Settings, log=lambda msg: None) -> dict[str, Any]:
    t0 = time.perf_counter()
    artifacts: dict[str, Any] = {}
    timing: dict[str, float] = {}
    warnings: list[str] = []
    for g in GATHERERS:
        log(f"gather {g.name}")
        t = time.perf_counter()
        try:
            artifacts[g.name] = g.gather(settings, artifacts)
        except Exception as e:
            artifacts[g.name] = GatherError(g.name, f"{type(e).__name__}: {e}")
            warnings.append(f"{g.name} gatherer failed: {type(e).__name__}: {e}")
        timing[f"gather.{g.name}"] = round(time.perf_counter() - t, 3)
    ds = artifacts.get("data")
    if ds is not None and hasattr(ds, "warnings"):
        warnings += ds.warnings

    answers = review.collect(settings)
    if answers["unknown"]:
        warnings.append(f"{review.FILE} answers questions ml-rules {rubric.VERSION} doesn't ask: "
                        f"{', '.join(answers['unknown'])}")

    products = {}
    t = time.perf_counter()
    for kind in ("check", "practice", "rule"):
        for aid, audit in REGISTRY.items():
            if audit.kind == kind:
                products[aid] = audit.execute(artifacts, settings)
        if kind == "check":
            artifacts["__checks__"] = dict(products)
    timing["audits"] = round(time.perf_counter() - t, 3)

    audits = {}
    for aid, audit in REGISTRY.items():
        p = products[aid]
        failed = p.score is not None and p.score < 1 and p.mode in ("binary", "numeric")
        audits[aid] = {
            "id": aid,
            "code": audit.code,
            "severity": rubric.CHECKS[audit.code]["level"] if audit.code else None,
            "kind": audit.kind,
            "title": (audit.failure_title if failed and audit.failure_title else audit.title),
            "description": audit.description,
            "score": p.score,
            "scoreDisplayMode": p.mode,
            "displayValue": p.display,
            "level": p.level,
            "refs": audit.refs,
            "details": p.details,
            "figure": p.figure,
            "evidence": [asdict(e) for e in p.evidence],
            "warnings": p.warnings,
            "explanation": p.explanation,
        }

    categories = {}
    for cat in CATEGORIES:
        categories[cat["id"]] = {
            "id": cat["id"], "title": cat["title"], "description": cat["description"],
            "section": cat.get("section"), "auditRefs": cat["auditRefs"],
            "score": scoring.category_score(cat, audits),
        }

    lhr: dict[str, Any] = {
        "plumbVersion": __version__,
        "fetchTime": datetime.now(UTC).isoformat(timespec="seconds"),
        "target": str(settings.root),
        "configPath": _rel(settings, settings.config_path),
        "configSettings": {
            "data": {k: (_rel(settings, v) if hasattr(v, "relative_to") else v)
                     for k, v in vars(settings.data).items()},
            "model": {k: (_rel(settings, v) if hasattr(v, "relative_to") else v)
                      for k, v in vars(settings.model).items()},
            "tolerances": settings.tolerances,
            "ignore": sorted(rubric.CODES[c] for c in settings.ignore),
            "creditOwnChecks": settings.credit_own_checks,
        },
        "environment": _environment(artifacts),
        "runWarnings": warnings,
        "mlTestScore": scoring.ml_test_score(audits),
        "categories": categories,
        "categoryGroups": GROUPS,
        "audits": audits,
        "review": answers,
        "rules": {k: rubric.SPEC[k] for k in ("name", "version", "digest")},
        "rubric": {"bands": [[u if u != float("inf") else None, t] for u, t in rubric.BANDS]},
        "timing": {**timing, "total": round(time.perf_counter() - t0, 3)},
    }
    lhr["budget"] = budget.evaluate(settings.budget, lhr) if settings.budget.has_assertions \
        else None
    lhr["actions"] = actions.collect(lhr)
    return lhr


def _environment(artifacts: dict[str, Any]) -> dict[str, Any]:
    repo, code, ds, ev = (artifacts.get(k) for k in ("repo", "code", "data", "model"))
    env: dict[str, Any] = {}
    if repo is not None and not isinstance(repo, GatherError):
        env.update(files=len(repo.files), python_files=len(repo.py_files),
                   notebooks=len(repo.notebooks), test_files=len(repo.test_files),
                   ci_files=sorted(repo.ci), ci_runs=repo.ci_runs)
    if code is not None and not isinstance(code, GatherError):
        env["lines_of_code"] = code.loc
    if ds is not None and not isinstance(ds, GatherError):
        env.update(rows=ds.n_rows, features=len(ds.features), task=ds.task, label=ds.label)
    if ev is not None and not isinstance(ev, GatherError):
        env.update(model=ev.model_type, framework=ev.framework, metric=ev.metric.name,
                   metric_value=ev.metric.show(ev.value), weighted=ev.weighted)
        if ev.alerts:
            env["alerts"] = next(r for r in ev.alerts["at"] if r["share"] == ev.alerts["share"])
        if ev.refit_params:
            env["refit_params"] = ev.refit_params
    return env
