from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

from plumb import config, review, rubric, runner
from plumb.cli import main
from plumb.report import html, markdown

MODEL_QUESTION = "test-set-used-once"
DATA_QUESTION = "data-origin-understood"
PROJECT_QUESTION = "risks-assessed"
RARE_QUESTION = "popularity-is-not-quality"


@pytest.fixture
def project(tmp_path: Path) -> Path:
    for name in ("train.csv", "test.csv", "model.joblib"):
        (tmp_path / name).write_text(name)
    (tmp_path / "plumb.toml").write_text(
        '[data]\ntrain = "train.csv"\ntest = "test.csv"\nlabel = "y"\n'
        '[model]\npath = "model.joblib"\n')
    return tmp_path


def _collect(root: Path) -> dict:
    return review.collect(config.load(root))


def _states(root: Path) -> dict[str, tuple[str, str | None]]:
    return {q["id"]: (q["state"], q["why"]) for q in _collect(root)["questions"]}


def _answer(root: Path, *rules: str, **changes: str | None) -> None:
    """Save an up-to-date answer to each question, with some fields changed or left out."""
    out = []
    for rule in rules:
        entry = {"asked": rubric.SPEC_RULES[rule]["ask"], "answer": f"About {rule}.",
                 **_collect(root)["fingerprints"], **changes}
        out.append(f"[{rule}]\n" + "".join(f"{k} = {json.dumps(v)}\n"
                                           for k, v in entry.items() if v is not None))
    (root / review.FILE).write_text("\n".join(out))


def test_every_question_starts_open(project):
    r = _collect(project)
    assert len(r["questions"]) == 16
    assert review.summary(r) == "0 of 11 answered"


def test_every_question_named_in_the_code_exists():
    people = {r["id"] for r in rubric.SPEC_RULES.values() if r["judged_by"] == "person"}
    assert set(review.ABOUT) <= people


def test_answers_count_and_a_rare_question_counts_once_answered(project):
    _answer(project, MODEL_QUESTION, RARE_QUESTION)
    assert review.summary(_collect(project)) == "2 of 12 answered"


def test_a_blank_answer_is_not_an_answer(project):
    _answer(project, MODEL_QUESTION, answer="  ")
    assert _states(project)[MODEL_QUESTION] == ("open", None)


@pytest.mark.parametrize("changed,stale", [("model.joblib", {MODEL_QUESTION}),
                                           ("test.csv", {MODEL_QUESTION, DATA_QUESTION}),
                                           ("train.csv", {MODEL_QUESTION, DATA_QUESTION})])
def test_only_answers_about_a_changed_file_need_checking(project, changed, stale):
    _answer(project, MODEL_QUESTION, DATA_QUESTION, PROJECT_QUESTION)
    assert _collect(project)["answered"] == 3
    (project / changed).write_text("retrained")
    states = _states(project)
    assert {q for q, (state, _) in states.items() if state == "check-again"} == stale
    assert "changed since" in (states[MODEL_QUESTION][1] or "")


def test_a_reworded_question_needs_checking(project):
    _answer(project, PROJECT_QUESTION, asked="An older wording?")
    assert "reworded" in (_states(project)[PROJECT_QUESTION][1] or "")


def test_an_answer_without_fingerprints_needs_checking(project):
    _answer(project, MODEL_QUESTION, model=None)
    assert "which model" in (_states(project)[MODEL_QUESTION][1] or "")


def test_nothing_goes_out_of_date_without_a_model_or_data(tmp_path):
    _answer(tmp_path, MODEL_QUESTION)
    assert _states(tmp_path)[MODEL_QUESTION] == ("answered", None)


@pytest.mark.parametrize("text,problem", [
    ("[a]\nanswer = 3\n", "quotes"), ("[a]\nanswr = 'x'\n", "answr"),
    ("a = 'x'\n", "table"), ("[a\n", review.FILE), ("[a]\n[a]\n", review.FILE)])
def test_a_broken_answers_file_is_a_config_error(tmp_path, capsys, text, problem):
    (tmp_path / review.FILE).write_text(text)
    assert main(["audit", str(tmp_path), "-q"]) == 2
    assert problem in capsys.readouterr().err


def test_answers_never_change_a_score_and_retired_ones_are_reported(tmp_path):
    before = runner.run(config.load(tmp_path))
    # Each phrase would earn points in an ordinary document.
    (tmp_path / review.FILE).write_text(
        '[risks-assessed]\nanswer = "PII is anonymized. Feature store. Canary, then rollback."\n'
        '[retired-rule]\nanswer = "Yes."\n')
    after = runner.run(config.load(tmp_path))
    assert after["mlTestScore"] == before["mlTestScore"]
    assert after["categories"] == before["categories"]
    assert after["review"]["answered"] == 1
    assert [w for w in after["runWarnings"] if "retired-rule" in w]


def test_reports_show_the_questions_and_escape_answers(tmp_path):
    _answer(tmp_path, PROJECT_QUESTION, asked="Old?", answer="<script>alert(1)</script>",
            by="Sam", on="2026-12-22")
    lhr = runner.run(config.load(tmp_path))
    page = html.render(lhr)
    assert "0 of 11 answered, 1 to check again" in page
    assert "<script>alert(1)" not in page and "&lt;script&gt;alert(1)" in page
    assert "Sam, 2026-12-22" in page
    assert page.count('<textarea class="answer" ') == 16
    assert "- Check again: Who is worse off" in markdown.render(lhr)


def test_the_readme_example_is_valid(tmp_path):
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    example = readme.split("## Questions only you can answer")[1].split("```toml\n")[1]
    (tmp_path / review.FILE).write_text(example.split("```")[0])
    (rule, entry), = tomllib.loads((tmp_path / review.FILE).read_text()).items()
    assert entry["asked"] == rubric.SPEC_RULES[rule]["ask"]
    assert review.load(tmp_path)
