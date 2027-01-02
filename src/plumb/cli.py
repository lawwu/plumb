"""plumb command line.

    plumb audit [PATH] [--config plumb.toml] [--budget budget.toml]
                [--out DIR] [--format html,json,md]
    plumb decide "..." --why "..."
                            record a decision, tied to the current model and data
    plumb context [PATH]    one page to catch up: decisions, experiments, audits,
                            and what to check again
    plumb rubric            print the ML Test Score and Rules of ML plumb scores against
    plumb init [PATH]       write a starter plumb.toml
    plumb research start|try|log|finish [PATH]
                            an autoresearch loop: score a change, keep it only if it's better

Exit status: 0 on success (an experiment that is discarded is still a success),
1 when a budget assertion at level "error" fails, 2 on a usage or config error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from plumb import __version__, actions, config, record, rubric
from plumb.categories import RULES_CHECKED
from plumb.report import html, markdown

STARTER = """\
# plumb.toml: tell plumb where your data and model are. Every section is optional.
# Paths are relative to this file. See `plumb rubric` for what is scored.

[data]
# train = "data/train.csv"
# test = "data/test.csv"
# label = "target"
# time_column = "event_date"
# id_columns = ["id"]
# weight = "sample_weight"   # if you sampled the rows: how many rows each one stands for
# slices = []
# sensitive = []

[model]
# path = "models/model.joblib"
# metric = "roc_auc"
# alert_budget = 0.01  # the share of rows someone can follow up, for recall and lift there

[research]
# build = "src/train.py:build_model"  # a function that returns an unfitted model
# edit = ["src/train.py"]             # the only files `plumb research` lets an agent change

[attest]
# "mlts-infra-6" = { level = "n/a", reason = "batch scoring only" }

[budget]
# min = { ml_test_score = 1.0, health = 0.8 }
# audits = { "train-test-overlap" = "error", "single-feature-leakage" = "error" }
# tolerances = { feature_drop = 0.005 }
"""


def _json_default(o):
    if isinstance(o, (set, frozenset)):
        return sorted(o)
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "item"):
        return o.item()
    return str(o)


def cmd_audit(args) -> int:
    from plumb import runner  # heavy imports only when auditing

    root = Path(args.path)
    if not root.is_dir():
        print(f"plumb: {root} is not a directory", file=sys.stderr)
        return 2
    try:
        settings = config.load(root, args.config and Path(args.config),
                               args.budget and Path(args.budget))
        # A mistake in the record should show now, not after a long audit.
        record.decisions(settings.root), record.audits(settings.root)
    except (ValueError, OSError) as e:
        print(f"plumb: config error: {e}", file=sys.stderr)
        return 2
    log = (lambda m: None) if args.quiet else (lambda m: print(f"· {m}", file=sys.stderr))
    lhr = runner.run(settings, log)

    out = Path(args.out) if args.out else settings.root / ".plumb"
    out.mkdir(parents=True, exist_ok=True)
    formats = {f.strip() for f in args.format.split(",")}
    written = []
    if "json" in formats:
        (out / "report.json").write_text(json.dumps(lhr, indent=2, default=_json_default))
        written.append(out / "report.json")
    if "md" in formats:
        (out / "report.md").write_text(markdown.render(lhr))
        written.append(out / "report.md")
    if "html" in formats:
        (out / "report.html").write_text(html.render(lhr, _json_default))
        written.append(out / "report.html")

    m = lhr["mlTestScore"]
    print(f"ML Test Score {m['score']:g} ({m['range']}): {m['interpretation']}")
    for c in lhr["categories"].values():
        s = "–" if c["score"] is None else round(c["score"] * 100)
        print(f"  {c['title']:<22} {s:>3}")
    for _, heading, _, todo in actions.grouped(lhr):
        print(f"\n{heading}")
        for a in todo:
            print(f"  - {a['title']}")
            for line in (a["found"], ", ".join(a["where"]) + (" and more" if a["more"] else ""), f"Do: {a['do']}"):
                if line and a["group"] != "later":
                    print(f"      {line}")
    if not lhr["actions"]:
        print(f"\n{actions.headline(lhr)}")
    print()
    for step in (actions.score_step(lhr), actions.question_step(lhr)):
        if step:
            print(step)
    for p in written:
        print(f"wrote {p}")
    _record_audit(args, settings, lhr)
    b = lhr["budget"]
    if b is not None:
        print(f"budget: {'passed' if b['passed'] else 'FAILED'} "
              f"({b['failed']} failed, {b['warned']} warned)")
        return 0 if b["passed"] else 1
    return 0


def _record_audit(args, settings: config.Settings, lhr: dict) -> None:
    """Save the audit if the project keeps a record. CI would only throw the file away."""
    has_record = record.folder(settings.root).is_dir()
    if args.record or (args.record is None and has_record and not os.environ.get("CI")):
        # default=: numbers from numpy, as in report.json
        path = record.save_audit(settings.root, json.loads(json.dumps(lhr, default=_json_default)))
        print(f"recorded in {path}" if path else "record: nothing new since the last saved audit")
    if has_record:
        again = [d["id"] for d in record.review_decisions(settings) if d["state"] != "holds"]
        if again:
            print(f"Decisions to check again: {', '.join(again)}. See `plumb context`.")


def cmd_decide(args) -> int:
    try:
        settings = config.load(Path(args.path))
        if args.confirm:
            if args.decision or args.check or args.about or args.replaces:
                raise ValueError("--confirm goes with --why and --by only")
            path = record.confirm(settings, args.confirm, args.why, args.by)
        else:
            path = record.decide(settings, args.decision or "", args.why or "", check=args.check,
                                 about=args.about, by=args.by, replaces=args.replaces)
    except (ValueError, OSError) as e:
        print(f"plumb: {e}", file=sys.stderr)
        return 2
    print(f"wrote {path}")
    return 0


def cmd_context(args) -> int:
    from plumb import context

    try:
        view = context.gather(config.load(Path(args.path)))
        print(json.dumps(view, indent=2, ensure_ascii=False) if args.json
              else context.render(view).rstrip())
    except (ValueError, OSError) as e:
        print(f"plumb: {e}", file=sys.stderr)
        return 2
    return 0


def cmd_rubric(args) -> int:
    print("ML Test Score (Breck et al., IEEE Big Data 2017)\n")
    for sec, title in rubric.SECTIONS.items():
        print(title)
        for n, t in enumerate(rubric.MLTS[sec], 1):
            print(f"  {rubric.mlts_id(sec, n):<15} {t}")
    print("\nScoring: 0.5 per test done manually and documented, 1 if automated and "
          "repeated;\nsum each section, final score = the minimum of the four sections.\n")
    for upper, text in rubric.BANDS:
        print(f"  ≤ {upper:<4} {text}" if upper != float("inf") else f"  > 5   {text}")
    ask = {n for rule, r in rubric.SPEC_RULES.items() if r["judged_by"] == "person"
           for n in rubric.rule_numbers(rule)}
    left_out = rubric.RULES_LEFT_OUT
    for heading, numbers in [("audited by plumb", RULES_CHECKED),
                             ("plumb doesn't check yet",
                              rubric.RULES.keys() - RULES_CHECKED - ask - left_out),
                             ("only a person can judge", ask - RULES_CHECKED),
                             ("left out of ml-rules", left_out)]:
        print(f"\nRules of ML {heading} (Zinkevich)\n")
        for n in sorted(numbers):
            print(f"  #{n:<3} {rubric.RULES[n]}")
    print(f"\nFrom ml-rules {rubric.VERSION}")
    return 0


def cmd_init(args) -> int:
    target = Path(args.path) / "plumb.toml"
    if target.exists():
        print(f"plumb: {target} already exists", file=sys.stderr)
        return 2
    target.write_text(STARTER)
    print(f"wrote {target}")
    return 0


def cmd_research(args) -> int:
    from plumb import research

    try:
        run = research.Run(Path(args.path))
        if args.action == "start":
            print(run.start(args.tag))
        elif args.action == "try":
            print(run.attempt(args.message)[1])
        elif args.action == "log":
            print(run.log())
        else:
            print(run.finish())
    except (research.ResearchError, ValueError, OSError) as e:
        print(f"plumb: {e}", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="plumb", description=__doc__.split("\n")[0])
    ap.add_argument("--version", action="version", version=f"plumb {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="audit an ML project")
    a.add_argument("path", nargs="?", default=".")
    a.add_argument("--config", help="plumb.toml (default: PATH/plumb.toml)")
    a.add_argument("--budget", help="a budget file; overrides [budget] in plumb.toml")
    a.add_argument("--out", help="output directory (default: PATH/.plumb)")
    a.add_argument("--format", default="html,json,md")
    a.add_argument("--record", action=argparse.BooleanOptionalAction,
                   help=f"save the result in {record.DIR}/ (default: if that folder exists, "
                        "except in CI)")
    a.add_argument("-q", "--quiet", action="store_true")
    a.set_defaults(fn=cmd_audit)
    d = sub.add_parser("decide", help="record a decision, or confirm that one still holds")
    d.add_argument("decision", nargs="?", help="what was decided, in a sentence")
    d.add_argument("--why", help="the reason; with --confirm, an optional note")
    d.add_argument("--check", metavar="ID", help="the plumb check it rests on, such as "
                   "beats-baselines: later audits then check the decision again for you")
    d.add_argument("--about", choices=["model", "data", "project"],
                   help="what a change to makes it worth checking again (default: "
                        "either; project: neither)")
    d.add_argument("--by", help="who decided (default: your git user name)")
    d.add_argument("--replaces", metavar="ID", help="the earlier decision this one replaces")
    d.add_argument("--confirm", metavar="ID", help="say an earlier decision still holds")
    d.add_argument("--path", default=".", help="the project (default: this folder)")
    d.set_defaults(fn=cmd_decide)
    c = sub.add_parser("context", help="print one page to catch up on the project")
    c.add_argument("path", nargs="?", default=".")
    c.add_argument("--json", action="store_true", help="the same as JSON, for other tools")
    c.set_defaults(fn=cmd_context)
    r = sub.add_parser("rubric", help="print the rubrics")
    r.set_defaults(fn=cmd_rubric)
    i = sub.add_parser("init", help="write a starter plumb.toml")
    i.add_argument("path", nargs="?", default=".")
    i.set_defaults(fn=cmd_init)
    e = sub.add_parser("research", help="run an autoresearch experiment loop")
    actions = e.add_subparsers(dest="action", required=True)
    for name, text in [("start", "score the unchanged code and create the run's branch"),
                       ("try", "score the current edits; commit or undo them"),
                       ("log", "show the rules, the score to beat and past experiments"),
                       ("finish", "score the first and best versions once on the test set")]:
        x = actions.add_parser(name, help=text)
        x.add_argument("path", nargs="?", default=".")
        if name == "start":
            x.add_argument("--tag", help="name of the run (default: today, like dec21)")
        if name == "try":
            x.add_argument("-m", "--message", required=True, help="what this experiment changes")
        x.set_defaults(fn=cmd_research)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
