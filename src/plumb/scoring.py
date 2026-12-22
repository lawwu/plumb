"""Category scores (Lighthouse) and the ML Test Score (Breck et al.)."""

from __future__ import annotations

from typing import Any

from plumb import rubric

SCORED = {"binary", "numeric"}


def category_score(category: dict[str, Any], audits: dict[str, dict[str, Any]]) -> float | None:
    """Weighted mean of the scored audits, as Lighthouse does it.

    Manual, informative, not-applicable and errored audits drop out of both
    numerator and denominator. A category with nothing scored has no score.
    """
    num = den = 0.0
    for ref in category["auditRefs"]:
        a = audits.get(ref["id"])
        if not a or a["scoreDisplayMode"] not in SCORED or ref["weight"] == 0:
            continue
        num += ref["weight"] * a["score"]
        den += ref["weight"]
    return round(num / den, 4) if den else None


def ml_test_score(audits: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Sum each section's points, then take the minimum across the four (section V.A).

    The paper has no not-applicable: a test that does not apply earns no points
    here either, which keeps the arithmetic the paper's. The report lists them.
    """
    sections: dict[str, dict[str, Any]] = {}
    for sec in rubric.SECTIONS:
        pts, na, levels = 0.0, [], {"automated": 0, "manual": 0, "none": 0}
        for n in range(1, 8):
            a = audits[rubric.mlts_id(sec, n)]
            if a["scoreDisplayMode"] == "notApplicable":
                na.append(n)
                continue
            pts += a["score"] or 0.0
            levels[a.get("level") or "none"] += 1
        sections[sec] = {"title": rubric.SECTIONS[sec], "points": pts, "max": 7,
                         "not_applicable": na, "levels": levels}
    final = min(s["points"] for s in sections.values())
    weakest = [k for k, s in sections.items() if s["points"] == final]
    return {
        "score": final,
        "range": rubric.band_label(final),
        "interpretation": rubric.band(final),
        "weakest": weakest,
        "sections": sections,
    }
