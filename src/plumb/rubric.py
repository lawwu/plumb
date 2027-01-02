"""The rubrics plumb scores against, read from ml-rules.json.

ml-rules.json is a copy of the bundle built by the ml-rules repo, where the published
rubrics and our own rules are kept. Never edit it here: change the rules there, raise their
version, and export a new copy. Reports print the version, so a score that moved because
the rules changed can be told from one that moved because the project did.

ML Test Score: Breck, Cai, Nielsen, Salib, Sculley, "The ML Test Score: A Rubric
for ML Production Readiness and Technical Debt Reduction", IEEE Big Data 2017.
The numbering (Tables I-IV) and scoring (section V.A, Table V) are the paper's; the test
titles and band texts are our own short labels.

Rules of ML: Martin Zinkevich, "Rules of Machine Learning: Best Practices for ML
Engineering", https://developers.google.com/machine-learning/guides/rules-of-ml
"""

from __future__ import annotations

import json
from importlib.resources import files
from typing import Any

SPEC: dict[str, Any] = json.loads(
    files("plumb").joinpath("ml-rules.json").read_text(encoding="utf-8"))
VERSION: str = SPEC["version"]
SPEC_RULES: dict[str, dict[str, Any]] = {r["id"]: r for r in SPEC["rules"]}

# The checks tools share, by ID. A check's name is plumb's audit id.
CHECKS: dict[str, dict[str, Any]] = {c["id"]: c for c in SPEC["checks"]}
CODES: dict[str, str] = {c["name"]: code for code, c in CHECKS.items()}
CHECKS_PAGE = "https://github.com/lawwu/ml-rules/blob/main/CHECKS.md"

_MLTS = SPEC["sources"]["ml-test-score"]
_ROM = SPEC["sources"]["rules-of-ml"]

# Section V.A: half a point for a test someone ran by hand and wrote up, a full point for one
# that a system runs again and again.
POINTS: dict[str, float] = _MLTS["scoring"]["points"]
SECTIONS: dict[str, str] = _MLTS["sections"]
MLTS: dict[str, list[str]] = {
    s: [i["title"] for i in _MLTS["items"].values() if i["section"] == s] for s in SECTIONS}

# Table V. Upper bounds are inclusive: (0,1] means 0 < s <= 1.
BANDS: list[tuple[float, str]] = [
    (b.get("up_to", float("inf")), b["text"]) for b in _MLTS["scoring"]["bands"]]

# All 43 headings; categories.RULES_CHECKED says which ones plumb audits.
RULES: dict[int, str] = {int(n): i["title"] for n, i in _ROM["items"].items()}
# Headings ml-rules has no rule for, each with its reason there.
RULES_LEFT_OUT: set[int] = {int(n) for n in _ROM.get("skipped", {})}


def check_name(given: str) -> str:
    """The name of a check given by ID, in any case, or by name."""
    given = given.strip()
    check = CHECKS.get(given.upper())
    name = check["name"] if check else given
    if name not in CODES:
        raise ValueError(f"no check {given!r}: plumb checks lists them")
    return name


def check_link(code: str) -> str:
    return f"{CHECKS_PAGE}#{code.lower()}"


def rule_numbers(rule_id: str) -> list[int]:
    """Google's numbers for one of our rules, e.g. beats-simple-baselines: 1 and 14."""
    refs = (r.split("#") for r in SPEC_RULES[rule_id]["sources"])
    return [int(item) for source, item in refs if source == "rules-of-ml"]


def mlts_id(section: str, n: int) -> str:
    return f"mlts-{section}-{n}"


def mlts_title(section: str, n: int) -> str:
    return MLTS[section][n - 1]


def band(score: float) -> str:
    for upper, text in BANDS:
        if score <= upper:
            return text
    return BANDS[-1][1]


def band_label(score: float) -> str:
    """Table V's range for a score, as the paper writes it."""
    if score == 0:
        return "0"
    for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 5)]:
        if lo < score <= hi:
            return f"({lo},{hi}]"
    return ">5"
