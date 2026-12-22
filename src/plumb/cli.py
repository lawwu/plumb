"""plumb command line.

    plumb audit [PATH] [--config plumb.toml] [--budget budget.toml]
                [--out DIR] [--format html,json,md]
    plumb rubric            print the ML Test Score and Rules of ML plumb scores against
    plumb init [PATH]       write a starter plumb.toml

Exit status: 0 on success, 1 when a budget assertion at level "error" fails,
2 on a usage or config error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from plumb import __version__, config, rubric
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
# slices = []
# sensitive = []

[model]
# path = "models/model.joblib"
# metric = "roc_auc"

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
    for p in written:
        print(f"wrote {p}")
    b = lhr["budget"]
    if b is not None:
        print(f"budget: {'passed' if b['passed'] else 'FAILED'} "
              f"({b['failed']} failed, {b['warned']} warned)")
        return 0 if b["passed"] else 1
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
    print("\nRules of ML audited (Zinkevich)\n")
    for n, t in rubric.RULES.items():
        print(f"  #{n:<3} {t}")
    return 0


def cmd_init(args) -> int:
    target = Path(args.path) / "plumb.toml"
    if target.exists():
        print(f"plumb: {target} already exists", file=sys.stderr)
        return 2
    target.write_text(STARTER)
    print(f"wrote {target}")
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
    a.add_argument("-q", "--quiet", action="store_true")
    a.set_defaults(fn=cmd_audit)
    r = sub.add_parser("rubric", help="print the rubrics")
    r.set_defaults(fn=cmd_rubric)
    i = sub.add_parser("init", help="write a starter plumb.toml")
    i.add_argument("path", nargs="?", default=".")
    i.set_defaults(fn=cmd_init)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
