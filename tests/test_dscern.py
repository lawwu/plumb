"""The Python side of the dscern mod. Its pane is tested in mods/dscern/tests/pane.test.mjs."""

import base64
import json
import subprocess
import sys
from pathlib import Path

import pytest

MOD = Path(__file__).parent.parent / "mods" / "dscern" / "python"


@pytest.fixture
def ask(tmp_path):
    proc = subprocess.Popen([sys.executable, str(MOD / "session.py")], cwd=tmp_path, text=True,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, encoding="utf-8")
    assert proc.stdin and proc.stdout
    stdin, stdout, number = proc.stdin, proc.stdout, iter(range(1, 100))

    def send(op, **body):
        n = next(number)
        stdin.write(json.dumps({"id": n, "op": op, **body}) + "\n")
        stdin.flush()
        reply = json.loads(stdout.readline())
        assert reply["id"] == n
        return reply

    yield send
    stdin.close()
    assert proc.wait(10) == 0  # it ends with its input


def test_a_run_keeps_variables_and_prints_the_last_value(ask):
    assert ask("run", code="x = 20")["output"] == ""
    assert ask("run", code="print('hi')\nx * 2")["output"] == "hi\n40\n"
    found = {v["name"]: v for v in ask("run", code="import os\ndef f(): pass\n_y = 1")["variables"]}
    assert found == {"x": {"name": "x", "type": "int", "detail": "20", "isTable": False}}


def test_an_error_quotes_the_line_and_keeps_what_was_printed(ask):
    reply = ask("run", code="print('before')\nint('a')")
    assert reply["output"] == "before\n"
    assert "int('a')" in reply["error"] and "ValueError" in reply["error"]
    assert "session.py" not in reply["error"]
    assert "SyntaxError" in ask("run", code="x =")["error"]
    assert "still running" in ask("run", code="exit()")["error"]


def test_nothing_the_code_writes_or_reads_breaks_the_replies(ask):
    code = "import os, subprocess\nos.write(1, b'raw')\nsubprocess.run(['echo', 'child'])\ninput()"
    assert "EOFError" in ask("run", code=code)["error"]
    assert ask("run", code="print('\\x1b[1mb')\nprint('a\\tc')")["output"] == "�[1mb\na   c\n"
    long = ask("run", code="print('a' * 50_000 + 'end')")["output"]
    assert len(long) < 21_000 and long.endswith("end\n") and "characters left out" in long


def test_a_table_is_paged_and_shortened(ask):
    ask("run", code="import pandas as pd\n"
                    "df = pd.DataFrame({'a': range(30), 'b': [None] + ['x' * 99] * 29, 3: 1.5})")
    page = ask("table", name="df", offset=28, limit=15)
    assert (page["rows"], page["columns"], len(page["body"])) == (30, 3, 2)
    assert [c["name"] for c in page["head"]] == ["a", "b", "3"]
    assert [c["missing"] for c in page["head"]] == [0, 1, 0]
    assert page["body"][0] == ["28", "x" * 23 + "…", "1.5"]
    assert "not a table" in ask("table", name="gone")["error"]
    ask("run", code="empty = pd.DataFrame()\nwide = pd.DataFrame([range(100)])")
    assert ask("table", name="empty")["body"] == []
    assert len(ask("table", name="wide")["head"]) == 40


def test_plots_come_back_as_pictures_once(ask):
    pytest.importorskip("matplotlib")
    reply = ask("run", code="import matplotlib.pyplot as plt\nfor t in 'ab':\n"
                            "    plt.figure()\n    plt.plot([1, 2])\n    plt.title(t)\nplt.show()")
    assert reply["error"] is None and reply["output"] == ""
    assert [p["title"] for p in reply["plots"]] == ["a", "b"]
    assert base64.b64decode(reply["plots"][0]["png"]).startswith(b"\x89PNG")
    assert reply["plots"][0]["width"] > reply["plots"][0]["height"] > 100
    assert ask("run", code="1")["plots"] == []


def project(root):
    ran = subprocess.run([sys.executable, str(MOD / "project.py"), str(root)], text=True,
                         capture_output=True, check=True, encoding="utf-8")
    return json.loads(ran.stdout)


def test_the_context_comes_from_plumb(tmp_path):
    assert project(tmp_path)["record"]["audit"] is None
    (tmp_path / "plumb.toml").write_text('[data]\ntrain = "a.csv"\n')
    from plumb import cli
    assert cli.main(["decide", "Use AUC", "--why", "Ranked list", "--about", "project",
                     "--path", str(tmp_path)]) == 0
    view = project(tmp_path)
    assert view["files"] == [{"name": "train", "path": "a.csv", "exists": False}]
    assert view["problem"] is None
    decision = view["record"]["decisions"][0]
    assert (decision["decision"], decision["state"]) == ("Use AUC", "holds")
    (tmp_path / "plumb.toml").write_text("[data\n")
    assert "plumb" in project(tmp_path)["problem"]
