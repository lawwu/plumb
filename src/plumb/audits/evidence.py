"""Detectors: find evidence in the repo that a practice is in place.

A detector returns Evidence items. Whether a piece of evidence counts as
*automated* (a full ML Test Score point) or *manual* (half a point) is decided
in one place, ``is_automated``: it is automated when it lives in a test that CI
runs, in CI config itself, in a file CI invokes, or is a bot that acts on its
own (Dependabot, Renovate). Anything else is evidence of a manual practice.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Callable
from typing import Any

from plumb.audits.base import Evidence
from plumb.gatherers.code import CodeIndex
from plumb.gatherers.pipeline import gate_status
from plumb.gatherers.repo import Repo

Detector = Callable[[dict[str, Any]], list[Evidence]]


def is_automated(repo: Repo, path: str) -> bool:
    if path in repo.ci or path in repo.dep_bots:
        return True
    if path in repo.test_files:
        return repo.ci_runs.get("tests", False)
    return repo.ci_mentions(path)


def _ev(a: dict[str, Any], path: str, line: int | None, what: str) -> Evidence:
    where = f"{path}:{line}" if line else path
    return Evidence(where, what, is_automated(a["repo"], path))


def imports(*prefixes: str, exclude_tests: bool = False) -> Detector:
    def detect(a):
        code: CodeIndex = a["code"]
        out = []
        for path, m in code.modules.items():
            if exclude_tests and path in a["repo"].test_files:
                continue
            hits = sorted(i for i in m.imports if any(
                i == p or i.startswith(p + ".") for p in prefixes))
            if hits:
                out.append(_ev(a, path, None, f"imports {hits[0]}"))
        return out
    return detect


def calls(*names: str, exclude_tests: bool = False) -> Detector:
    """Match a call by its last dotted segment (``GridSearchCV``) or full name."""
    def detect(a):
        out = []
        for path, m in a["code"].modules.items():
            if exclude_tests and path in a["repo"].test_files:
                continue
            for c in m.calls:
                if c.name.split(".")[-1] in names or c.name in names:
                    out.append(_ev(a, path, c.line, f"calls {c.name}()"))
                    break
        return out
    return detect


def kwarg(name: str) -> Detector:
    def detect(a):
        out = []
        for path, m in a["code"].modules.items():
            for c in m.calls:
                if name in c.kwargs:
                    out.append(_ev(a, path, c.line, f"passes {name}= to {c.name}()"))
                    break
        return out
    return detect


def attr(name: str) -> Detector:
    def detect(a):
        return [_ev(a, p, None, f"reads .{name}")
                for p, m in a["code"].modules.items() if name in m.attrs]
    return detect


def files(*globs: str) -> Detector:
    def detect(a):
        out = []
        for f in a["repo"].files:
            low = f.lower()
            if any(fnmatch.fnmatch(low, g.lower()) for g in globs):
                out.append(_ev(a, f, None, "file present"))
        return out
    return detect


def code_text(pattern: str, exclude_tests: bool = False) -> Detector:
    rx = re.compile(pattern, re.IGNORECASE | re.MULTILINE)

    def detect(a):
        out = []
        for path, m in a["code"].modules.items():
            if exclude_tests and path in a["repo"].test_files:
                continue
            hit = rx.search(m.source)
            if hit:
                line = m.source.count("\n", 0, hit.start()) + 1
                out.append(_ev(a, path, line, f"matches “{hit.group(0)[:60]}”"))
        return out
    return detect


def doc_text(pattern: str) -> Detector:
    """Search docs and config files (markdown, yaml, toml, json)."""
    rx = re.compile(pattern, re.IGNORECASE | re.MULTILINE)

    def detect(a):
        out = []
        for path, text in a["repo"].texts.items():
            hit = rx.search(text)
            if hit:
                line = text.count("\n", 0, hit.start()) + 1
                out.append(_ev(a, path, line, f"mentions “{hit.group(0)[:60]}”"))
        return out
    return detect


def ci_text(pattern: str) -> Detector:
    rx = re.compile(pattern, re.IGNORECASE | re.MULTILINE)

    def detect(a):
        out = []
        for path, text in a["repo"].ci.items():
            hit = rx.search(text)
            if hit:
                line = text.count("\n", 0, hit.start()) + 1
                out.append(Evidence(f"{path}:{line}", f"CI runs “{hit.group(0)[:60]}”", True))
        return out
    return detect


def tests_importing(pattern: str) -> Detector:
    """Test files that import a local module whose path matches ``pattern``."""
    rx = re.compile(pattern, re.IGNORECASE)

    def detect(a):
        code: CodeIndex = a["code"]
        out = []
        for t in sorted(a["repo"].test_files):
            if t not in code.modules:
                continue
            targets = [p for p in code.local_imports(t) if rx.search(p) and "test" not in p]
            if targets:
                out.append(_ev(a, t, None, f"tests {', '.join(sorted(targets)[:3])}"))
        return out
    return detect


def test_functions(pattern: str) -> Detector:
    rx = re.compile(pattern, re.IGNORECASE)

    def detect(a):
        out = []
        for t in sorted(a["repo"].test_files):
            m = a["code"].modules.get(t)
            if not m:
                continue
            for name, line in m.functions:
                if name.startswith("test") and rx.search(name):
                    out.append(_ev(a, t, line, f"defines {name}()"))
                    break
        return out
    return detect


def collect(a: dict[str, Any], detectors: list[Detector]) -> list[Evidence]:
    seen, out = set(), []
    for d in detectors:
        for e in d(a):
            if e.where not in seen:
                seen.add(e.where)
                out.append(e)
    return out


def _pipelines(a: dict[str, Any]):
    pl = a.get("pipeline")
    return pl.pipelines if hasattr(pl, "pipelines") else []


def pipeline_role(role: str, what: str) -> Detector:
    """Steps of a compiled pipeline with this role. A pipeline step runs on every
    pipeline run, so it counts as automated."""
    def detect(a):
        return [Evidence(f"{p.source} · {s.name}", what, True)
                for p in _pipelines(a) for s in p.with_role(role)]
    return detect


def pipeline_gates() -> Detector:
    """Upload and deploy steps that run only if an evaluation step's result allows."""
    def detect(a):
        out = []
        for p in _pipelines(a):
            for s in p.with_role("upload") + p.with_role("deploy"):
                if gate_status(p, s)[0] == "gated":
                    out.append(Evidence(f"{p.source} · {s.name}",
                                        "runs only if the evaluation step's condition passes",
                                        True))
        return out
    return detect


def schedules() -> Detector:
    """Code that creates a Vertex AI pipeline schedule. The script runs once, but the
    schedule then repeats on Vertex, so it counts as automated."""
    found = calls("create_schedule", "PipelineJobSchedule")

    def detect(a):
        return [Evidence(e.where, f"{e.what} (a Vertex AI pipeline schedule)", True)
                for e in found(a)]
    return detect
