from __future__ import annotations

import copy
import json
import subprocess
import tomllib
from pathlib import Path

import pytest

from plumb import config, context, record, runner
from plumb.cli import main

CHECK = "beats-baselines"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    for name in ("train.csv", "test.csv", "model.joblib"):
        (tmp_path / name).write_text(name)
    (tmp_path / "plumb.toml").write_text(
        '[data]\ntrain = "train.csv"\ntest = "test.csv"\nlabel = "y"\n'
        '[model]\npath = "model.joblib"\n')
    return tmp_path


@pytest.fixture(scope="session")
def report(tmp_path_factory) -> dict:
    """A real report, of an empty project."""
    return runner.run(config.load(tmp_path_factory.mktemp("empty")))


def _load(root: Path) -> config.Settings:
    return config.load(root)


def _audit(root: Path, report: dict, when: str, score: float = 1.0, found: str = "ok") -> dict:
    """The report an audit of the project's files would give, with one check's result."""
    lhr = copy.deepcopy(report)
    lhr["fetchTime"] = f"{when}T00:00:00+00:00"
    lhr["review"]["fingerprints"] = record.review.fingerprints(_load(root))
    lhr["audits"][CHECK] |= {"score": score, "scoreDisplayMode": "binary", "displayValue": found}
    return lhr


def _page(root: Path) -> str:
    return context.render(context.gather(_load(root)))


def _states(root: Path) -> dict[str, tuple[str, str]]:
    return {d["decision"]: (d["state"], d["reason"]) for d in record.review_decisions(_load(root))}


def test_a_decision_holds_until_its_model_or_data_changes(project):
    record.decide(_load(project), "Drop region", "No gain")
    record.decide(_load(project), "Use weekly data", "Daily is noisy", about="data")
    record.decide(_load(project), "Call customers", "They asked", about="project")
    assert {s for s, _ in _states(project).values()} == {"holds"}
    (project / "model.joblib").write_text("retrained")
    states = _states(project)
    assert states["Drop region"] == ("recheck", "The model changed since.")
    assert states["Use weekly data"][0] == states["Call customers"][0] == "holds"
    (project / "test.csv").write_text("new")
    assert _states(project)["Drop region"][1] == "The model and data changed since."
    assert _states(project)["Use weekly data"][0] == "recheck"
    assert _states(project)["Call customers"][0] == "holds"


def test_an_audit_checks_a_decision_that_names_its_check(project, report):
    with pytest.raises(ValueError, match="Run `plumb audit` first"):
        record.decide(_load(project), "Keep trees", "They win", check=CHECK)
    record.save_audit(project, _audit(project, report, "2026-01-01", 1.0, "yours 0.8"))
    record.decide(_load(project), "Keep trees", "They win", check=CHECK)

    (project / "model.joblib").write_text("second")
    assert _states(project)["Keep trees"][0] == "unaudited"
    record.save_audit(project, _audit(project, report, "2026-01-02", 1.0, "yours 0.9"))
    state, why = _states(project)["Keep trees"]
    assert state == "holds" and "still passes: yours 0.9" in why

    (project / "model.joblib").write_text("third")
    record.save_audit(project, _audit(project, report, "2026-01-03", 0.0, "linear 0.9"))
    state, why = _states(project)["Keep trees"]
    assert state == "recheck" and "passed (yours 0.8). Now it fails: linear 0.9" in why


@pytest.mark.parametrize("check,message", [("no-such-check", "no check is called"),
                                           ("staleness-curve", "didn't pass or fail")])
def test_a_check_that_cannot_be_compared_is_refused(project, report, check, message):
    record.save_audit(project, _audit(project, report, "2026-01-01"))
    with pytest.raises(ValueError, match=message):
        record.decide(_load(project), "A", "B", check=check)


def test_confirming_ties_a_decision_to_the_current_model(project):
    path = record.decide(_load(project), "Drop region", "No gain", by="Sam")
    (project / "model.joblib").write_text("retrained")
    record.confirm(_load(project), "region", "Tried it again", by="Ana")
    assert _states(project)["Drop region"][0] == "holds"
    saved = tomllib.loads(path.read_text())
    assert (saved["by"], saved["checked_by"], saved["note"]) == ("Sam", "Ana", "Tried it again")
    record.confirm(_load(project), "region", by="Ana")
    assert "note" not in tomllib.loads(path.read_text())


def test_a_replaced_decision_is_no_longer_listed(project):
    record.decide(_load(project), "Use AUC", "Usual")
    record.decide(_load(project), "Use recall at 1%", "We call 1%", replaces="use-auc")
    assert list(_states(project)) == ["Use recall at 1%"]


def test_decisions_can_be_made_before_there_is_a_model_or_data(tmp_path):
    record.decide(_load(tmp_path), "Optimize recall", "Misses cost more")
    assert _states(tmp_path)["Optimize recall"] == ("holds", "")
    page = _page(tmp_path)
    assert "No audit yet" in page and "Optimize recall" in page
    with pytest.raises(ValueError, match="names no model"):
        record.decide(_load(tmp_path), "A", "B", about="model")
    # Files that turn up later were not what it was about.
    (tmp_path / "m.joblib").write_text("x")
    (tmp_path / "plumb.toml").write_text('[model]\npath = "m.joblib"\n')
    assert _states(tmp_path)["Optimize recall"][0] == "holds"


def test_someone_without_the_files_sees_the_last_saved_audit(project, report):
    record.decide(_load(project), "Drop region", "No gain")
    (project / "model.joblib").write_text("retrained")
    record.save_audit(project, _audit(project, report, "2026-01-01"))
    for name in ("train.csv", "test.csv", "model.joblib"):
        (project / name).unlink()
    assert _states(project)["Drop region"][0] == "recheck"
    assert "model and data can't be read here" in _page(project)


def test_an_audit_is_saved_only_when_it_says_something_new(project, report):
    assert record.save_audit(project, _audit(project, report, "2026-01-01"))
    slower = _audit(project, report, "2026-01-02")
    slower["audits"]["prediction-latency"]["displayValue"] = "9 ms/row"
    assert record.save_audit(project, slower) is None
    assert record.save_audit(project, _audit(project, report, "2026-01-03", 0.0))
    page = _page(project)
    assert f"new: {CHECK}" in page
    assert page.index("2026-01-03 |") < page.index("2026-01-01 |")


@pytest.mark.parametrize("text", ['She said "no" \\ then\nleft', "Déjà vu 🎉", "tab\there \x7f"])
def test_any_text_survives_the_file(project, text):
    path = record.decide(_load(project), text, text)
    assert tomllib.loads(path.read_text(encoding="utf-8"))["why"] == record._line(text)


@pytest.mark.parametrize("body,message", [
    ('decision = "A"\n', "needs why"),
    ('decision = "A"\nwhy = "B"\nwhom = "C"\n', "unknown setting"),
    ('decision = "A"\nwhy = "B"\nabout = "model"\n', "about must be"),
    ('decision = "A"\nwhy = "B"\ncheck = "x"\n', "needs result"),
    ("decision = \n", "a.toml")])
def test_a_mistake_in_a_decision_file_is_named(project, capsys, body, message):
    path = record.folder(project) / "decisions" / "a.toml"
    path.parent.mkdir(parents=True)
    path.write_text(body)
    for command in ("context", "audit"):
        assert main([command, str(project)]) == 2
        assert message in capsys.readouterr().err


def test_the_commands(project, capsys, monkeypatch):
    monkeypatch.delenv("CI", raising=False)
    subprocess.run(["git", "init", "-q", str(project)], check=True)
    where = ["--path", str(project)]
    assert main(["audit", str(project), "-q"]) == 0
    assert not record.folder(project).exists()  # no record until someone asks for one
    assert main(["audit", str(project), "-q", "--record"]) == 0
    assert "recorded in" in capsys.readouterr().out
    assert main(["decide", "Drop region", "--why", "No gain", "--by", "Sam", *where]) == 0
    assert main(["decide", "Drop region", "--why", "No gain", *where]) == 2
    assert main(["decide", "Drop plan", *where]) == 2  # no reason
    (project / "model.joblib").write_text("retrained")
    monkeypatch.setenv("CI", "true")
    capsys.readouterr()
    assert main(["audit", str(project), "-q"]) == 0
    out = capsys.readouterr().out
    assert "recorded in" not in out and "Decisions to check again: " in out
    monkeypatch.delenv("CI")
    assert main(["audit", str(project), "-q"]) == 0
    assert len(record.audits(project)) == 2
    assert main(["decide", "--confirm", "drop-region", *where]) == 0
    capsys.readouterr()
    assert main(["context", str(project)]) == 0
    out = capsys.readouterr().out
    assert "Drop region" in out and "(Sam, " in out and "Check again" not in out
    assert main(["context", str(project), "--json"]) == 0
    view = json.loads(capsys.readouterr().out)
    assert view["format"] == 1 and view["decisions"][0]["state"] == "holds"


def test_the_record_earns_no_points(tmp_path):
    before = runner.run(config.load(tmp_path))
    record.decide(_load(tmp_path), "Feature store, canary, then rollback",
                  "PII is anonymized. Latency and throughput are monitored.")
    after = runner.run(config.load(tmp_path))
    assert after["categories"] == before["categories"]


def test_context_lists_experiments_and_says_when_the_data_changed(project):
    now = record.review.fingerprints(_load(project))
    tries = [{"n": "0", "status": "keep", "description": "baseline", "gain": ""},
             {"n": "1", "status": "discard", "description": "drop region", "gain": "-0.0010"}]
    run = {"tag": "dec24", "on": "2026-12-24T00:00:00+00:00", "metric": "roc_auc",
           "data": now["data"], "verdict": None, "tries": tries}
    record.save_experiments(project, "dec24", run)
    page = _page(project)
    assert "1 tried, 0 kept. Not finished" in page and "discard: drop region (-0.0010)" in page
    assert "data changed since" not in page
    (project / "train.csv").write_text("new")
    assert "data changed since" in _page(project)
    assert json.loads(record.experiment_file(project, "dec24").read_text())["tag"] == "dec24"
