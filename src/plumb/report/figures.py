"""Figures for findings, drawn as plain HTML so the text stays readable at any width.

Checks describe a figure as data (``plumb.audits.base``); this draws it. The approach is that of
Lawrence Wu's html-explainer skill (github.com/lawwu/skills): one question per figure, real
numbers written on it, the limit it is judged by drawn in, and a line saying what to notice.
"""

from __future__ import annotations

from datetime import date
from html import escape
from typing import Any

CSS = """
.fig{margin:10px 0 4px;padding:12px 14px;background:var(--surface-2);border-radius:8px}
.fig .ft{font-weight:600;font-size:13px}.fig .ax{font-size:12px;color:var(--text-secondary)}
.fig figcaption{font-size:13px;margin-top:8px}
/* One grid for all rows, so the same value is at the same place in each. */
.rows{display:grid;grid-template-columns:fit-content(190px) minmax(80px,1fr) auto;gap:0 10px;
font-size:12.5px}
.fr{display:grid;grid-column:1/-1;grid-template-columns:subgrid;align-items:center}
@media (max-width:720px){.rows{grid-template-columns:fit-content(110px) minmax(80px,1fr) auto}
.fr .v{white-space:normal!important;max-width:84px}}
.fr .l{text-align:right;overflow-wrap:anywhere;line-height:1.25;padding:2px 0}
.fr .v{font-variant-numeric:tabular-nums;white-space:nowrap}
.fr .p{position:relative;min-height:24px;height:100%}
.fr .p>*{position:absolute}
.fr .stem{top:calc(50% - 1px);height:2px;background:var(--accent);opacity:.45}
.fr .dot{top:calc(50% - 5px);width:10px;height:10px;margin-left:-5px;border-radius:50%;
background:var(--accent)}
.fr .dot.was{background:var(--surface-2);box-shadow:inset 0 0 0 2px var(--accent)}
.fr .range{top:calc(50% - 4px);height:8px;border-radius:4px;background:var(--accent);opacity:.35}
.fr .range.bad{opacity:.35}
.fr .bar{top:5px;bottom:5px;border-radius:3px;background:var(--accent)}
.fr .bad{background:var(--critical);opacity:1}.fr .dot.bad{border-radius:0;transform:rotate(45deg)}
.fr .v.flag{color:var(--critical-text);font-weight:600}
.fr .lim{top:0;bottom:0;width:0;border-left:1.5px dashed var(--text-secondary)}
.fr .ll{white-space:nowrap;color:var(--text-secondary);font-size:12px;bottom:2px}
.fr .zone{top:0;bottom:0;background:color-mix(in srgb,var(--critical) 16%,transparent)}
.share{grid-column:1/-1;display:grid;grid-template-columns:repeat(25,1fr);gap:3px;max-width:420px;margin-top:8px}
.share i{aspect-ratio:1;border-radius:2px;background:color-mix(in srgb,var(--accent) 30%,transparent)}
.share i.bad{background:var(--critical)}
"""


def _row(label: str, plot: str, value: str = "", flag: bool = False) -> str:
    mark = "▲ " if flag else ""
    return (f'<div class="fr"><span class="l">{escape(label)}</span><span class="p">{plot}</span>'
            f'<span class="v{" flag" if flag else ""}">{mark}{escape(value)}</span></div>')


def _limit_label(at: float, text: str) -> str:
    """Beside its line, on whichever side has room."""
    side = f"right:{100 - at:.2f}%" if at > 50 else f"left:{at:.2f}%"
    return _row("", f'<span class="ll" style="{side}">{escape(text)}</span>')


def _dots(f: dict[str, Any]) -> str:
    lo, hi = f["domain"]

    def at(v: float) -> float:
        return min(max((v - lo) / (hi - lo), 0), 1) * 100

    limits = "".join(f'<span class="lim" style="left:{at(x["value"]):.2f}%"></span>'
                     for x in f["limits"])
    rows = []
    for r in f["rows"]:
        start = at(r["was"]) if "was" in r else at(f["base"])
        end, bad = at(r["value"]), " bad" if r["flag"] else ""
        spread = (f'<span class="range{bad}" style="left:{at(r["low"]):.2f}%;'
                  f'width:{at(r["high"]) - at(r["low"]):.2f}%"></span>') if "low" in r else ""
        was = f'<span class="dot was" style="left:{start:.2f}%"></span>' if "was" in r else ""
        rows.append(_row(r["label"], (
            f'{limits}<span class="stem{bad}" style="left:{min(start, end):.2f}%;'
            f'width:{abs(end - start):.2f}%"></span>{spread}{was}'
            f'<span class="dot{bad}" style="left:{end:.2f}%"></span>'), r["text"], r["flag"]))
    # One limit is named above the rows and a second below, so the names can't collide.
    labels = [_limit_label(at(x["value"]), x["label"]) for x in f["limits"]]
    return "".join(labels[:1] + rows + labels[1:])


def _spans(f: dict[str, Any]) -> str:
    days = {k: date.fromisoformat(d).toordinal() for r in f["rows"]
            for k, d in ((r["start"], r["start"]), (r["end"], r["end"]))}
    lo, width = min(days.values()), max(max(days.values()) - min(days.values()), 1)

    def place(start: str, end: str) -> str:
        left = (days[start] - lo) / width * 100
        return f"left:{left:.2f}%;width:{max((days[end] - days[start]) / width * 100, 0.8):.2f}%"

    zone = ""
    if f["overlap"]:
        for d in f["overlap"]:
            days.setdefault(d, date.fromisoformat(d).toordinal())
        zone = f'<span class="zone" style="{place(*f["overlap"])}"></span>'
    return "".join(_row(r["label"], f'{zone}<span class="bar" '
                                    f'style="{place(r["start"], r["end"])}"></span>',
                        f"{r['start']} – {r['end']}") for r in f["rows"])


def _share(f: dict[str, Any]) -> str:
    # At least one square: a share worth flagging shouldn't round away to nothing.
    n = min(max(round(f["share"] * 100), 1), 100)
    cells = "".join(f'<i class="{"bad" if i < n else ""}"></i>' for i in range(100))
    return f'<div class="share" aria-hidden="true">{cells}</div>'


DRAW = {"dots": _dots, "spans": _spans, "share": _share}


def render(f: dict[str, Any] | None) -> str:
    if not f:
        return ""
    axis = f'<div class="ax">{escape(f["axis"])}</div>' if f["axis"] else ""
    return (f'<figure class="fig"><div class="ft">{escape(f["title"])}</div>{axis}'
            f'<div class="rows">{DRAW[f["type"]](f)}</div>'
            f'<figcaption><b>Read it as:</b> {escape(f["caption"])}</figcaption></figure>')
