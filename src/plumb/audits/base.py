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
  ignored       the project's plumb.toml or --ignore turned it off; no score
  error         the audit or a gatherer it needs failed; no score
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from plumb import rubric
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
    figure: dict[str, Any] | None = None  # from dots, spans or share, below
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

    @property
    def code(self) -> str | None:
        """The check's permanent ID, such as MLR201; practice and rule audits have none."""
        return rubric.CODES.get(self.id)

    def execute(self, artifacts: dict[str, Any], settings: Settings) -> Product:
        if self.id in settings.ignore:
            return Product(None, "ignored", explanation=f"{self.code} is turned off")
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


# Figures: what to draw, as data. ``plumb.report.figures`` draws them.

MAX_ROWS = 14


def dots(title: str, axis: str, caption: str, rows: list[dict[str, Any]],
         limits: Sequence[tuple[float, str]] = (), base: float | None = None,
         ) -> dict[str, Any] | None:
    """One dot per row: label, value, text and flag, and ``was`` for a before and after.

    ``low`` and ``high`` draw a range behind the dot.

    ``limits`` are lines to judge the values by, and ``base`` is where the stems start.
    """
    rows = [r for r in rows if math.isfinite(r["value"])]
    if not rows:
        return None
    seen = [*(r[k] for r in rows for k in ("value", "was", "low", "high") if k in r),
            *(v for v, _ in limits), *([] if base is None else [base])]
    lo, hi = min(seen), max(seen)
    pad = (hi - lo or 1) * 0.04
    if len(rows) > MAX_ROWS:
        axis += f". The first {MAX_ROWS} of {len(rows)}"
    return {"type": "dots", "title": title, "axis": axis, "caption": caption,
            "rows": rows[:MAX_ROWS], "limits": [{"value": v, "label": lab} for v, lab in limits],
            "base": lo - pad if base is None else base,
            "domain": [lo if lo == base else lo - pad, hi + pad]}


def spans(title: str, caption: str, rows: list[dict[str, str]],
          overlap: tuple[str, str] | None) -> dict[str, Any]:
    """Periods on one time axis. Rows have a label, a start and an end date."""
    return {"type": "spans", "title": title, "axis": "", "caption": caption, "rows": rows,
            "overlap": overlap}


def share(title: str, caption: str, part: float) -> dict[str, Any]:
    return {"type": "share", "title": title, "axis": "Each square is 1% of the rows",
            "caption": caption, "share": part}


def fmt(v: float | None, digits: int = 3) -> str:
    """At least ``digits`` decimals, and two figures of a small number, so 0.0042 isn't 0.004."""
    if v is None:
        return "–"
    if v and math.isfinite(v):
        digits = max(digits, min(1 - math.floor(math.log10(abs(v))), 8))
    return f"{v:.{digits}f}"


def pct(v: float | None) -> str:
    """A share as a percentage. A rare one keeps two figures, so 0.0042 is 0.42% and not 0%."""
    if v is None:
        return "–"
    return f"{v * 100:.1f}%" if v >= 0.1 or not v else f"{fmt(v * 100, 1)}%"
