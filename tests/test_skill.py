"""The ml-review skill in skills/: its rules match plumb's, and its script runs."""

import re
import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[1]
SKILL = ROOT / "skills/ml-review"


def test_rules_match_ml_rules():
    render = runpy.run_path(str(ROOT / "docs/ml-review/make_rules.py"))["render"]
    assert (SKILL / "references/rules.md").read_text() == render(), (
        "run: python docs/ml-review/make_rules.py")


def test_header_parses_and_links_exist():
    text = (SKILL / "SKILL.md").read_text()
    header = yaml.safe_load(text.split("---")[1])
    assert header["name"] == SKILL.name
    assert 0 < len(header["description"]) <= 1024
    for link in re.findall(r"\]\((\S+?)\)", text):
        assert (SKILL / link).exists(), link


def test_measure_finds_copies_and_a_leak(tmp_path):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=400), "plan": rng.choice(["a", "b"], 400),
                       "y": rng.integers(0, 2, 400)})
    df["leak"] = df["y"]
    test = pd.concat([df.iloc[300:], df.iloc[:25]])
    df.iloc[:300].to_csv(tmp_path / "train.csv", index=False)
    test.to_csv(tmp_path / "test.csv", index=False)
    out = subprocess.run([sys.executable, str(SKILL / "scripts/measure.py"),
                          str(tmp_path / "train.csv"), str(tmp_path / "test.csv"), "y"],
                         capture_output=True, text=True, check=True).stdout
    assert "every column: 25 (20.0%)" in out
    assert next(line for line in out.splitlines() if line.startswith("leak|")).endswith("|1.0")
