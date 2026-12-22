"""Audit base types, following Lighthouse's audit contract.

An audit declares its metadata and the artifacts it needs, and returns a
Product: a score in [0, 1] (or None), a score display mode, a one-line display
value and structured details for the report. It never touches the target.

Score display modes, as in Lighthouse:
  binary        pass (1) or fail (0)
  numeric       a score in [0, 1]
  manual        a human must check this; no score
  informative   shown for context; no score
  notApplicable the target has nothing to audit here; no score
  error         the audit or a gatherer it needs failed; no score
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from plumb.config import Settings
from plumb.gatherers.base import GatherError


@dataclass
class Evidence:
    where: str  # "path:line" or a description
    what: str
    automated: bool = False


@dataclass
class Product:
    score: float | None
    mode: str = "numeric"
    display: str = ""
    details: dict[str, Any] | None = None
    evidence: list[Evidence] = field(default_factory=list)
    level: str | None = None  # practice audits: none | manual | automated | n/a
    warnings: list[str] = field(default_factory=list)
    explanation: str | None = None


class NotApplicable(Exception):
    """Raise from an audit when the target has nothing for it to audit."""


@dataclass
class Audit:
    id: str
    title: str
    description: str
    requires: list[str]
    run: Callable[[dict[str, Any], Settings], Product]
    kind: str = "check"  # practice (one MLTS test or rule) | check (a measurement)
    refs: list[str] = field(default_factory=list)  # e.g. mlts-data-2, rule-22
    failure_title: str | None = None
    group: str | None = None  # report grouping inside a category

    def execute(self, artifacts: dict[str, Any], settings: Settings) -> Product:
        for name in self.requires:
            a = artifacts.get(name)
            if isinstance(a, GatherError):
                return Product(None, "error", explanation=f"{name} gatherer failed: {a.message}")
            if a is None:
                return Product(None, "notApplicable",
                               explanation=f"no {name} configured in plumb.toml")
        try:
            return self.run(artifacts, settings)
        except NotApplicable as e:
            return Product(None, "notApplicable", explanation=str(e))
        except Exception as e:  # an audit bug must not sink the run
            return Product(None, "error", explanation=f"{type(e).__name__}: {e}")


REGISTRY: dict[str, Audit] = {}


def audit(id: str, title: str, description: str, requires: list[str], *, kind="check",
          refs=(), failure_title=None, group=None):
    def wrap(fn):
        REGISTRY[id] = Audit(id, title, description, list(requires), fn, kind, list(refs),
                             failure_title, group)
        return fn
    return wrap


def table(headings: list[tuple[str, str]], items: list[dict[str, Any]]) -> dict[str, Any]:
    """Lighthouse-style table details: headings are (key, label) pairs."""
    return {"type": "table", "headings": [{"key": k, "label": lab} for k, lab in headings],
            "items": items}


def fmt(v: float | None, digits: int = 3) -> str:
    return "–" if v is None else f"{v:.{digits}f}"
