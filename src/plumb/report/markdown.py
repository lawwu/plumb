"""Markdown report: short enough for a PR comment or a CI job summary."""

from __future__ import annotations

from typing import Any

from plumb import review, rubric


def _pct(score: float | None) -> str:
    return "–" if score is None else str(round(score * 100))


def _dot(score: float | None) -> str:
    if score is None:
        return "⚪"
    return "🟢" if score >= 0.9 else "🟠" if score >= 0.5 else "🔴"


def render(lhr: dict[str, Any]) -> str:
    m = lhr["mlTestScore"]
    out = [f"# plumb report · `{lhr['target'].rsplit('/', 1)[-1]}`", ""]
    out.append(f"**ML Test Score: {m['score']:g}** (range {m['range']}): {m['interpretation']}")
    out.append("")
    out.append(f"*The minimum across the four sections; weakest: "
               f"{', '.join(rubric.SECTIONS[s] for s in m['weakest'])}.*")
    out.append("")
    out.append("| Category | Score | |")
    out.append("| --- | ---: | --- |")
    for c in lhr["categories"].values():
        extra = ""
        if c.get("section"):
            sec = m["sections"][c["section"]]
            lv = sec["levels"]
            extra = (f"{sec['points']:g} / 7 points · {lv['automated']} automated, "
                     f"{lv['manual']} manual, {lv['none']} missing")
        out.append(f"| {_dot(c['score'])} {c['title']} | {_pct(c['score'])} | {extra} |")
    out.append("")

    failing = [a for a in lhr["audits"].values() if a["kind"] != "practice"
               and a["scoreDisplayMode"] in ("binary", "numeric") and a["score"] < 0.9]
    if failing:
        out += ["## Failing checks", ""]
        for a in sorted(failing, key=lambda a: a["score"]):
            out.append(f"- {_dot(a['score'])} **{a['title']}**: {a['displayValue']}")
        out.append("")

    missing = [a for a in lhr["audits"].values() if a["kind"] == "practice"
               and a["level"] == "none"]
    if missing:
        out += ["## ML Test Score tests not in place", ""]
        for a in missing:
            out.append(f"- {a['title']}: {a['description']}")
        out.append("")

    r = lhr["review"]
    out += [f"## Questions only you can answer: {review.summary(r)}", ""]
    again = [q for q in r["questions"] if q["state"] == "check-again"]
    out += [f"- Check again: {q['ask']} {q['why']}" for q in again]
    out += [""] if again else []

    errors = [a for a in lhr["audits"].values() if a["scoreDisplayMode"] == "error"]
    if errors:
        out += ["## Errors", ""]
        out += [f"- `{a['id']}`: {a['explanation']}" for a in errors]
        out.append("")

    b = lhr.get("budget")
    if b:
        out += [f"## Budget: {'passed ✅' if b['passed'] else 'FAILED ❌'}", ""]
        for r in b["assertions"]:
            mark = "✅" if r["passed"] else ("⚠️" if r["level"] == "warn" else "❌")
            out.append(f"- {mark} `{r['assertion']}` expected {r.get('expected', '')}, "
                       f"got {r.get('actual', r.get('message'))}")
        out.append("")
    if lhr["runWarnings"]:
        out += ["## Run warnings", ""] + [f"- {w}" for w in lhr["runWarnings"]] + [""]
    out.append(f"<sub>plumb {lhr['plumbVersion']} · rules {lhr['rules']['version']} · {lhr['fetchTime']} · "
               f"{lhr['timing']['total']:.1f}s</sub>")
    return "\n".join(out) + "\n"
