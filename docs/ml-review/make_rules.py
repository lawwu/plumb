"""Write the ml-review skill's rules.md from ml-rules.json, so it never holds a second rule set.

    python docs/ml-review/make_rules.py
"""

import json
from pathlib import Path

GROUPS = {
    "measurement": "A number can show it",
    "evidence": "The code or documents show it",
    "person": "Only a person can settle it: look for an answer in the project, or ask the question",
}

ROOT = Path(__file__).parents[2]
SOURCE = ROOT / "src/plumb/ml-rules.json"
TARGET = ROOT / "skills/ml-review/references/rules.md"


def render() -> str:
    data = json.loads(SOURCE.read_text())
    out = ["# The rules", "",
           "Generated from [ml-rules](https://github.com/lawwu/ml-rules) "
           f"{data['version']} (`{data['digest'][:19]}`) by plumb's `docs/ml-review/make_rules.py`. "
           "Change them there. The sources and their licences are listed there too."]
    for kind, heading in GROUPS.items():
        out += ["", f"## {heading}", ""]
        for r in (r for r in data["rules"] if r["judged_by"] == kind):
            only = f" *Only for {r['only_for']}.*" if r.get("only_for") else ""
            note = f" Note: {r['note']}" if r.get("note") else ""
            ask = f" Ask: {r['ask']}" if r.get("ask") else ""
            out.append(f"- `{r['id']}`: {r['says']}{only}{note}{ask}")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    TARGET.write_text(render())
