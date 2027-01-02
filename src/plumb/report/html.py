"""Self-contained HTML report: one file, no network, light and dark.

What to do comes first. The rest follows Lighthouse (a summary, then each category's
audits, failing first, expandable). The summary is a hero figure for the ML Test Score
and a meter list for the categories. Status colors always travel with an icon
and a word (▲ fail, ■ average, ● pass), never color alone. The full report
JSON is embedded for tooling.
"""

from __future__ import annotations

import json
from html import escape
from typing import Any

from plumb import actions, review, rubric
from plumb.audits.base import fmt, pct
from plumb.report import figures

CSS = """
.viz-root{color-scheme:light;--surface-1:#fff;--surface-2:#f6f6f4;--line:#e4e4e0;
--text-primary:#191919;--text-secondary:#666;--good:#0aac23;--warning:#fbb315;
--critical:#dc3c3d;--good-text:#006c10;--warning-text:#8a5a00;--critical-text:#b3261e;
--accent:#257de0;font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;
background:var(--surface-1);color:var(--text-primary);margin:0}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{
color-scheme:dark;--surface-1:#191919;--surface-2:#222;--line:#333;--text-primary:#efefef;
--text-secondary:#9c9c9c;--good-text:#5fd36f;--warning-text:#fbb315;--critical-text:#f28b82;
--accent:#338ced}}
:root[data-theme="dark"] .viz-root{color-scheme:dark;--surface-1:#191919;--surface-2:#222;
--line:#333;--text-primary:#efefef;--text-secondary:#9c9c9c;--good-text:#5fd36f;
--warning-text:#fbb315;--critical-text:#f28b82;--accent:#338ced}
.wrap{max-width:980px;margin:0 auto;padding:32px 24px 64px}
header .meta{color:var(--text-secondary);font-size:13px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:18px;margin:40px 0 4px}
h3{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--text-secondary);
margin:22px 0 6px}
.muted{color:var(--text-secondary)}
.summary{display:grid;grid-template-columns:minmax(220px,300px) 1fr;gap:32px;margin-top:24px;
padding:24px;background:var(--surface-2);border-radius:12px}
@media (max-width:720px){.summary{grid-template-columns:1fr}}
.hero .label{font-size:13px;color:var(--text-secondary)}
.hero .fig{font-size:64px;font-weight:650;line-height:1.05;margin:4px 0}
.hero .fig small{font-size:20px;font-weight:500;color:var(--text-secondary)}
.hero .band{font-size:14px}
.meters{display:grid;gap:10px;align-content:start}
.meter{display:grid;grid-template-columns:170px 1fr 44px 92px;gap:12px;align-items:center;
text-decoration:none;color:inherit}
.meter .name{font-weight:550;font-size:14px}
.meter .sub{display:block;font-size:12px;color:var(--text-secondary);font-weight:400}
.track{height:8px;border-radius:4px;overflow:hidden}
.track>span{display:block;height:100%;border-radius:4px}
.meter .num{text-align:right;font-variant-numeric:tabular-nums;font-weight:600}
@media (max-width:720px){.meter{grid-template-columns:1fr 44px 92px}.meter .track{grid-column:1/-1;
grid-row:2}}
.st{font-size:12px;font-weight:600;white-space:nowrap}
.st.good{color:var(--good-text)}.st.warning{color:var(--warning-text)}
.st.critical{color:var(--critical-text)}.st.none{color:var(--text-secondary)}
.cells{display:inline-flex;gap:3px;margin-left:6px;vertical-align:middle}
.cells i{width:9px;height:9px;border-radius:2px;border:1.5px solid var(--accent)}
.cells i.automated{background:var(--accent)}
.cells i.manual{background:linear-gradient(135deg,var(--accent) 50%,transparent 50%)}
.cells i.na{border-style:dashed;border-color:var(--text-secondary)}
.budget{margin-top:16px;padding:12px 16px;border-radius:8px;border:1px solid var(--line)}
details.audit{border-top:1px solid var(--line)}
details.audit>summary{list-style:none;cursor:pointer;display:grid;
grid-template-columns:22px 1fr auto;gap:10px;padding:10px 4px;align-items:baseline}
details.audit>summary::-webkit-details-marker{display:none}
details.audit>summary:hover{background:var(--surface-2)}
details.audit[open]>summary{background:var(--surface-2)}
.ico{font-size:13px;text-align:center}
.ico.good{color:var(--good)}.ico.warning{color:var(--warning)}.ico.critical{color:var(--critical)}
.ico.none{color:var(--text-secondary)}
.t{font-weight:500}.dv{color:var(--text-secondary);font-size:13px;margin-left:8px}
.chip{font-size:12px;padding:1px 8px;border-radius:10px;border:1px solid var(--line);
white-space:nowrap;color:var(--text-secondary)}
.body{padding:4px 4px 16px 36px;font-size:14px}
.refs{display:flex;flex-wrap:wrap;gap:6px;margin:8px 0}
p a{color:inherit}
.warn{color:var(--warning-text);font-size:13px;margin:6px 0}
table{border-collapse:collapse;width:100%;margin-top:10px;font-size:13px}
th{text-align:left;font-weight:600;color:var(--text-secondary);border-bottom:1px solid var(--line);
padding:4px 8px}
td{padding:4px 8px;border-bottom:1px solid var(--line);vertical-align:top}
td.n{text-align:right;font-variant-numeric:tabular-nums}
.code,.todo li a.code{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;
color:var(--text-secondary);margin-right:4px}
code{font:12px ui-monospace,SFMono-Regular,Menlo,monospace}
footer{margin-top:48px;font-size:12px;color:var(--text-secondary)}
.toggle{float:right;font:inherit;font-size:12px;background:none;border:1px solid var(--line);
color:var(--text-secondary);border-radius:6px;padding:2px 8px;cursor:pointer}
.answer{width:100%;box-sizing:border-box}
.answer,.who{font:inherit;color:inherit;background:var(--surface-1);padding:6px 8px;
border:1px solid var(--text-secondary);border-radius:6px}
.saved{white-space:pre-wrap}
.todo{margin-top:24px}.todo h2{margin:0 0 4px}
.todo h3{font-size:15px;text-transform:none;letter-spacing:0;color:inherit;margin:24px 0 0}
.todo .muted{margin:2px 0}
.todo ol{margin:8px 0 0;padding:0;list-style:none}
.todo li{padding:10px 0;border-top:1px solid var(--line)}
.todo li p{margin:2px 0;font-size:14px;overflow-wrap:anywhere}
.todo li a{font-weight:600;color:inherit}
.rare{margin:16px 0}.rare>summary{cursor:pointer;color:var(--text-secondary);margin-bottom:8px}
.copy{font:inherit;font-weight:600;padding:6px 14px;border-radius:6px;cursor:pointer;
border:1px solid var(--text-primary);background:var(--text-primary);color:var(--surface-1)}
"""

JS = """
document.querySelector('.toggle').addEventListener('click',()=>{const r=document.documentElement;
const dark=r.dataset.theme?r.dataset.theme==='dark':matchMedia('(prefers-color-scheme: dark)').matches;
r.dataset.theme=dark?'light':'dark'});
const show=()=>{const e=document.getElementById(decodeURIComponent(location.hash.slice(1)));
if(e?.matches('details')){e.open=true;e.scrollIntoView()}};
addEventListener('hashchange',show);show();
document.querySelector('.todo').addEventListener('click',e=>{
if(e.target.closest('a')?.hash===location.hash)show()});
"""

# Builds the whole answers file: what was saved, with anything typed here replacing it. JSON's
# string escapes are all valid in TOML.
REVIEW_JS = r"""
(()=>{const report=JSON.parse(document.getElementById('plumb-report').textContent);
const {file,answers,questions,fingerprints}=report.review,out=document.querySelector('.file');
const said=document.querySelector('.said');
document.querySelector('.copy').addEventListener('click',async()=>{
const all=structuredClone(answers),d=new Date();let typed=0;
const today=[d.getFullYear(),d.getMonth()+1,d.getDate()].map(n=>String(n).padStart(2,'0')).join('-');
const by=document.querySelector('.who').value.trim();
for(const box of document.querySelectorAll('textarea[data-id]')){const answer=box.value.trim();
if(!answer)continue;typed++;
all[box.dataset.id]={asked:questions.find(q=>q.id===box.dataset.id).ask,answer,by,on:today,
rules:report.rules.version,...fingerprints}}
if(!typed){said.textContent='Type an answer first.';return}
out.value=Object.entries(all).map(([id,a])=>`[${JSON.stringify(id)}]\n`+Object.entries(a)
.filter(([,v])=>v).map(([k,v])=>`${k} = ${JSON.stringify(v)}\n`).join('')).join('\n');
out.hidden=false;
try{await navigator.clipboard.writeText(out.value);
said.textContent=`Copied. Replace everything in ${file} with it.`}
catch{out.select();said.textContent=`Copy the text below and replace everything in ${file} with it.`}
})})();
"""


def _status(score: float | None) -> tuple[str, str, str]:
    """(css class, icon, word) — the word always accompanies the color."""
    if score is None:
        return "none", "–", "n/a"
    score = round(score * 100) / 100  # status agrees with the number shown
    if score >= 0.9:
        return "good", "●", "Pass"
    if score >= 0.5:
        return "warning", "■", "Average"
    return "critical", "▲", "Fail"


def _audit_status(a: dict[str, Any]) -> tuple[str, str, str]:
    mode = a["scoreDisplayMode"]
    if mode == "error":
        return "critical", "!", "Error"
    if mode in ("notApplicable", "informative", "manual", "ignored"):
        return "none", {"notApplicable": "–", "informative": "i", "manual": "?",
                        "ignored": "–"}[mode], mode
    if a["kind"] == "practice":
        lvl = a["level"]
        return {"automated": ("good", "●", "Automated"), "manual": ("warning", "■", "Manual"),
                "none": ("critical", "▲", "Not in place")}[lvl]
    return _status(a["score"])


def _track(score: float | None) -> str:
    cls, _, _ = _status(score)
    color = {"good": "var(--good)", "warning": "var(--warning)",
             "critical": "var(--critical)", "none": "var(--line)"}[cls]
    pct = 0 if score is None else round(score * 100)
    # Unfilled track: a lighter step of the fill's own hue.
    return (f'<div class="track" style="background:color-mix(in srgb,{color} 18%,transparent)">'
            f'<span style="width:{pct}%;background:{color}"></span></div>')


def _cells(lhr, section: str) -> str:
    out = []
    for n in range(1, 8):
        a = lhr["audits"][rubric.mlts_id(section, n)]
        lvl = "na" if a["scoreDisplayMode"] == "notApplicable" else a["level"]
        out.append(f'<i class="{lvl}" title="{section.title()} {n}: {escape(lvl)}"></i>')
    return f'<span class="cells" aria-hidden="true">{"".join(out)}</span>'


def _ref_label(ref: str) -> str:
    if ref.startswith("mlts-"):
        _, sec, n = ref.split("-")
        return f"MLTS {sec.title()} {n}"
    if ref.startswith("rule-"):
        return f"Rule #{ref[5:]}"
    if ref.startswith("check:"):
        return f"check: {ref[6:]}"
    return ref


def _details(d: dict[str, Any] | None) -> str:
    if not d or d.get("type") != "table" or not d["items"]:
        return ""
    heads = d["headings"]
    th = "".join(f"<th>{escape(h['label'])}</th>" for h in heads)
    rows = []
    for item in d["items"]:
        tds = []
        for h in heads:
            v = item.get(h["key"], "")
            num = isinstance(v, (int, float)) and not isinstance(v, bool)
            tds.append(f'<td class="{"n" if num else ""}">{escape(str(v))}</td>')
        rows.append(f"<tr>{''.join(tds)}</tr>")
    return f"<table><thead><tr>{th}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _code(code: str | None) -> str:
    """A check's ID, linked to what it means."""
    return (f'<a class="code" href="{escape(rubric.check_link(code))}">{escape(code)}</a> '
            if code else "")


def _audit(a: dict[str, Any], extra_chip: str = "") -> str:
    cls, ico, word = _audit_status(a)
    refs = "".join(f'<span class="chip">{escape(_ref_label(r))}</span>' for r in a["refs"]
                   if r != a["id"])
    warns = "".join(f'<div class="warn">■ {escape(w)}</div>' for w in a["warnings"])
    expl = f'<p class="muted">{escape(a["explanation"])}</p>' if a.get("explanation") else ""
    if a["severity"] == "tip" and cls in ("warning", "critical"):
        cls, ico, word = "none", "i", "Tip"
    chip = f'<span class="chip">{escape(word)}</span>' if extra_chip == "" else extra_chip
    return (
        f'<details class="audit" id="{escape(a["id"])}"><summary>'
        f'<span class="ico {cls}" aria-label="{escape(word)}">{ico}</span>'
        f'<span>{_code(a["code"])}<span class="t">{escape(a["title"])}</span>'
        f'<span class="dv">{escape(a["displayValue"] or "")}</span></span>{chip}</summary>'
        f'<div class="body"><p>{escape(a["description"])}</p>'
        f'{f"<div class=refs>{refs}</div>" if refs else ""}{warns}{expl}'
        f'{figures.render(a["figure"])}{_details(a["details"])}</div></details>'
    )


def _bucket(a) -> int:
    mode = a["scoreDisplayMode"]
    if mode == "error":
        return 0
    if mode in ("binary", "numeric"):
        return 1 if a["score"] < 0.9 else 3
    return {"manual": 2, "informative": 4, "notApplicable": 5, "ignored": 6}[mode]


BUCKETS = {0: "Errors", 1: "Needs attention", 2: "Manual", 3: "Passed",
           4: "Informative", 5: "Not applicable", 6: "Turned off"}


def _category(lhr, cat: dict[str, Any]) -> str:
    audits = lhr["audits"]
    cls, ico, _ = _status(cat["score"])
    score = "–" if cat["score"] is None else round(cat["score"] * 100)
    head = (f'<h2 id="cat-{cat["id"]}">{escape(cat["title"])} '
            f'<span class="st {cls}">{ico} {score}</span></h2>'
            f'<p class="muted">{escape(cat["description"])}</p>')
    if cat.get("section"):
        sec = lhr["mlTestScore"]["sections"][cat["section"]]
        head += (f'<p class="muted">{sec["points"]:g} of 7 points: ● automated = 1, '
                 f'■ manual = ½, ▲ not in place = 0.</p>')
        return head + "".join(_audit(audits[r["id"]]) for r in cat["auditRefs"])
    body = []
    groups = {}
    for r in cat["auditRefs"]:
        groups.setdefault(_bucket(audits[r["id"]]), []).append(r)
    for b in sorted(groups):
        body.append(f"<h3>{BUCKETS[b]}</h3>")
        for r in sorted(groups[b], key=lambda r: (r.get("rule") or [0])[0]):
            a = audits[r["id"]]
            chip = ""
            if r.get("rule"):
                chip = '<span class="chip">' + ", ".join(f"Rule #{n}" for n in r["rule"]) + \
                       "</span>"
            body.append(_audit(a, chip))
    return head + "".join(body)


GROUP_STATUS = {"first": ("critical", "▲"), "unchecked": ("none", "?"), "next": ("warning", "■"),
                "later": ("none", "–")}


def _todo(lhr: dict[str, Any]) -> str:
    def item(a: dict[str, Any]) -> str:
        title = escape(a["title"])
        if a["audits"]:
            title = f'<a href="#{escape(a["audits"][0])}">{title}</a>'
        else:
            title = f'<span class="t">{title}</span>'
        budget = ' <span class="chip">Fails the budget</span>' if a["failsBudget"] else ""
        where = ", ".join(f"<code>{escape(n)}</code>" for n in a["where"])
        where += " and more" if a["more"] else ""
        found = "<br>".join(x for x in (escape(a["found"]), where) if x)
        figure = "".join(figures.render(lhr["audits"][x]["figure"]) for x in a["audits"][:1])
        return (f"<li>{_code(a['code'])}{title}{budget}<p>{escape(a['do'])}</p>"
                + (f'<p class="muted">{found}</p>' if found else "")
                + "".join(f'<p class="warn">■ {escape(n)}</p>' for n in a["notes"])
                + figure + "</li>")

    body = ""
    for group, heading, why, todo in actions.grouped(lhr):
        cls, ico = GROUP_STATUS[group]
        head = f'<span class="ico {cls}" aria-hidden="true">{ico}</span> {heading}'
        rows = f'<p class="muted">{escape(why)}</p><ol>{"".join(map(item, todo))}</ol>'
        if group == "later" and len(lhr["actions"]) > len(todo):
            body += (f'<details class="rare"><summary>{heading} ({len(todo)})</summary>{rows}'
                     f"</details>")
        else:
            body += f"<h3>{head}</h3>{rows}"
    steps = [(actions.score_step(lhr), f"cat-mlts-{lhr['mlTestScore']['weakest'][0]}"),
             (actions.question_step(lhr), "questions")]
    links = "".join(f'<p><a href="#{to}">{escape(text)}</a></p>' for text, to in steps if text)
    return (f'<section class="todo"><h2>What to do</h2>'
            f"<p>{escape(actions.headline(lhr))}</p>{body}{links}</section>")


def _question(q: dict[str, Any], saved: dict[str, str]) -> str:
    cls, ico, word = {"check-again": ("warning", "■", "Check again"),
                      "open": ("none", "?", "Not answered"),
                      "answered": ("good", "●", "Answered")}[q["state"]]
    ask = escape(q["ask"])
    body = f'<p class="muted">{escape(q["says"])}</p>'
    if q["onlyFor"]:
        body += f'<p class="muted">Only for {escape(q["onlyFor"])}.</p>'
    if q["why"]:
        body += f'<div class="warn">■ {escape(q["why"])}</div>'
    hint = "Your answer"
    if q["state"] != "open":
        # Shown, not put in the box, so nobody approves an old answer without reading it.
        signed = ", ".join(saved[k] for k in ("by", "on") if saved.get(k))
        body += (f'<p class="saved">{escape(saved["answer"])}</p>'
                 f'<p class="muted">{escape(signed)}</p>')
        hint = "A new answer, or the same one if it still holds"
    return (f'<details class="audit" id="ask-{escape(q["id"])}"'
            f'{" open" if q["state"] == "check-again" else ""}><summary>'
            f'<span class="ico {cls}" aria-hidden="true">{ico}</span><span class="t">{ask}</span>'
            f'<span class="chip">{word}</span></summary><div class="body">{body}'
            f'<textarea class="answer" rows="2" data-id="{escape(q["id"])}" aria-label="{ask}" '
            f'placeholder="{hint}"></textarea></div></details>')


def _review(r: dict[str, Any]) -> str:
    order = ["check-again", "open", "answered"]
    questions = sorted(r["questions"], key=lambda q: order.index(q["state"]))
    rare = [q for q in questions if q["onlyFor"] and q["state"] == "open"]

    def show(some: list[dict[str, Any]]) -> str:
        return "".join(_question(q, r["answers"].get(q["id"], {})) for q in some)

    body = ""
    for about, title in (("model", "About this model"), ("project", "About the project")):
        body += f"<h3>{title}</h3>" + show(
            [q for q in questions if q["about"] == about and q not in rare])
    if rare:
        body += (f'<details class="rare"><summary>{len(rare)} more, only for some kinds of model'
                 f"</summary>{show(rare)}</details>")
    blind = "" if any(r["fingerprints"].values()) else (
        " plumb.toml names no model or data, so plumb can't tell when an answer goes out of date.")
    return (f'<h2 id="questions">Questions only you can answer '
            f'<span class="st none">{escape(review.summary(r))}</span></h2>'
            f'<p class="muted">Not scored. Answers are kept in <code>{escape(r["file"])}</code>, '
            f'beside <code>plumb.toml</code>.{blind}</p>{body}'
            f'<p><label>Your name <input class="who" autocomplete="name"></label> '
            f'<button class="copy" type="button">Copy answers</button> '
            f'<span class="said" role="status"></span></p>'
            f'<textarea class="answer file" rows="12" readonly hidden '
            f'aria-label="Contents for {escape(r["file"])}"></textarea>')


def render(lhr: dict[str, Any], default=str) -> str:
    m = lhr["mlTestScore"]
    name = lhr["target"].rstrip("/").rsplit("/", 1)[-1]
    env = lhr["environment"]
    meta = [f"plumb {lhr['plumbVersion']}", f"rules {lhr['rules']['version']}", lhr["fetchTime"]]
    if env.get("rows"):
        meta.append(f"{env['rows'].get('train', 0):,} train / {env['rows'].get('test', 0):,} "
                    f"test rows · {env.get('features')} features · {env.get('task')}")
    if env.get("model"):
        mv = env.get("metric_value")
        weighted = "weighted " if env.get("weighted") else ""
        meta.append(f"{env['model']} · {weighted}{env['metric']} "
                    f"{fmt(mv)}")
        if top := env.get("alerts"):
            meta.append(f"top {pct(top['share'])} of rows: recall {pct(top['recall'])}, "
                        f"lift {top['lift']:.1f}×")

    meters = []
    for cat in lhr["categories"].values():
        cls, ico, word = _status(cat["score"])
        sub = ""
        if cat.get("section"):
            sec = m["sections"][cat["section"]]
            sub = f'<span class="sub">{sec["points"]:g} / 7 pts{_cells(lhr, cat["section"])}</span>'
        num = "–" if cat["score"] is None else round(cat["score"] * 100)
        meters.append(
            f'<a class="meter" href="#cat-{cat["id"]}"><span class="name">'
            f'{escape(cat["title"])}{sub}</span>{_track(cat["score"])}'
            f'<span class="num">{num}</span><span class="st {cls}">{ico} {word}</span></a>'
        )

    weakest = ", ".join(rubric.SECTIONS[s] for s in m["weakest"])
    budget = ""
    b = lhr.get("budget")
    if b:
        cls = "good" if b["passed"] else "critical"
        word = "● Budget passed" if b["passed"] else "▲ Budget failed"
        rows = "".join(
            f"<tr><td class='ico {'good' if r['passed'] else ('warning' if r['level'] == 'warn' else 'critical')}'>"
            f"{'●' if r['passed'] else ('■' if r['level'] == 'warn' else '▲')}</td>"
            f"<td><code>{escape(r['assertion'])}</code></td>"
            f"<td>{escape(str(r.get('expected', '')))}</td>"
            f"<td>{escape(str(r.get('actual', r.get('message', ''))))}</td></tr>"
            for r in b["assertions"])
        budget = (f'<div class="budget"><span class="st {cls}">{word}</span> '
                  f'<span class="muted">{b["failed"]} failed, {b["warned"]} warned</span>'
                  f"<table><thead><tr><th></th><th>Assertion</th><th>Expected</th>"
                  f"<th>Actual</th></tr></thead><tbody>{rows}</tbody></table></div>")

    warnings = "".join(f'<div class="warn">■ {escape(w)}</div>' for w in lhr["runWarnings"])
    data = json.dumps(lhr, default=default).replace("<", "\\u003c")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>plumb · {escape(name)}</title><style>{CSS}{figures.CSS}</style></head>
<body class="viz-root"><div class="wrap">
<header><button class="toggle" type="button">Light / dark</button>
<h1>plumb report · {escape(name)}</h1>
<div class="meta">{" · ".join(escape(x) for x in meta)}</div></header>
{_todo(lhr)}
<h2>Scores</h2>
<section class="summary">
<div class="hero"><div class="label">ML Test Score</div>
<div class="fig">{m["score"]:g}<small> · range {escape(m["range"])}</small></div>
<div class="band">{escape(m["interpretation"])}</div>
<p class="muted" style="font-size:13px">The minimum of the four sections' points
(each out of 7). Weakest: {escape(weakest)}.</p></div>
<div class="meters">{"".join(meters)}</div>
</section>
{budget}{warnings}
{_review(lhr["review"])}
{"".join(_category(lhr, c) for c in lhr["categories"].values())}
<footer>
<p>Scored against <em>The ML Test Score: A Rubric for ML Production Readiness and Technical
Debt Reduction</em> (Breck, Cai, Nielsen, Salib, Sculley; IEEE Big Data 2017) and
<em><a href="https://developers.google.com/machine-learning/guides/rules-of-ml">Rules of Machine
Learning</a></em> (Zinkevich; created and shared by Google, used under
<a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>). Practice audits are heuristics over the repo;
every piece of evidence counted is listed so a reviewer can disagree with it.</p>
<p>Gather and audit time {lhr["timing"]["total"]:.1f}s.</p>
</footer></div>
<script type="application/json" id="plumb-report">{data}</script>
<script>{JS}{REVIEW_JS}</script></body></html>"""
