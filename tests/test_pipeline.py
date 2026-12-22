"""Compiled Vertex AI / Kubeflow pipeline specs: parsing, roles, gates and checks.

No ``from __future__ import annotations`` here: KFP reads component type hints at
decoration time and can't resolve string annotations.
"""

import json
import sys
import textwrap
from pathlib import Path

import pytest
import yaml

from plumb import config, runner
from plumb.gatherers.pipeline import gate_status, image_pin, load_spec_file, parse_spec

kfp = pytest.importorskip("kfp")
from kfp import compiler, dsl

DIGEST = "python:3.11@sha256:" + "a" * 64


@dsl.component(base_image=DIGEST)
def validate_data(path: str) -> str:
    return path


@dsl.component(base_image="python:3.11")
def train_model(path: str, model: dsl.Output[dsl.Model]):
    pass


@dsl.component(base_image="python:3.11")
def evaluate_model(model: dsl.Input[dsl.Model]) -> float:
    return 0.8


@dsl.component(base_image="python:latest")
def upload_model(model: dsl.Input[dsl.Model]) -> str:
    return "projects/p/locations/l/models/m"


@dsl.component(base_image="python")
def deploy_model(model_name: str):
    pass


@dsl.pipeline(name="gated")
def gated(path: str = "gs://b/data.csv"):
    v = validate_data(path=path)
    t = train_model(path=v.output)
    t.set_caching_options(False)
    e = evaluate_model(model=t.outputs["model"])
    with dsl.If(e.output >= 0.7, name="quality-gate"):
        u = upload_model(model=t.outputs["model"])
        deploy_model(model_name=u.output)


@dsl.pipeline(name="after-eval")
def after_eval(path: str = "gs://b/data.csv"):
    t = train_model(path=path)
    e = evaluate_model(model=t.outputs["model"])
    upload_model(model=t.outputs["model"]).after(e)


@dsl.pipeline(name="ungated")
def ungated(path: str = "gs://b/data.csv"):
    t = train_model(path=path)
    upload_model(model=t.outputs["model"])


def _compile(fn, path: Path) -> Path:
    compiler.Compiler().compile(fn, str(path))
    return path


def _parse(fn, tmp_path: Path):
    path = _compile(fn, tmp_path / f"{fn.name}.yaml")
    spec = load_spec_file(path)
    assert spec is not None
    return parse_spec(spec, path.name)


def _step(p, name):
    return next(s for s in p.steps.values() if s.component == f"comp-{name}")


def test_steps_roles_and_lineage(tmp_path):
    p = _parse(gated, tmp_path)
    roles = {s.component.removeprefix("comp-"): s.roles for s in p.steps.values()}
    assert roles == {"validate-data": {"validate_data"}, "train-model": {"train"},
                     "evaluate-model": {"evaluate"}, "upload-model": {"upload"},
                     "deploy-model": {"deploy"}}
    deploy = _step(p, "deploy-model")
    assert {s.component for s in p.upstream_of(deploy)} >= {
        "comp-upload-model", "comp-evaluate-model", "comp-train-model", "comp-validate-data"}
    assert deploy.conditions and "evaluate" in deploy.conditions[0]["expr"].replace("-", "")
    assert _step(p, "train-model").caching is False  # set_caching_options(False)
    assert _step(p, "evaluate-model").caching is True


@pytest.mark.parametrize("fn,status", [(gated, "gated"), (after_eval, "after-eval"),
                                       (ungated, "ungated")])
def test_gate_status(tmp_path, fn, status):
    p = _parse(fn, tmp_path)
    assert gate_status(p, _step(p, "upload-model"))[0] == status


@pytest.mark.parametrize("image,pin", [(DIGEST, "digest"), ("python:3.11", "tag"),
                                       ("python:latest", "floating"), ("python", "floating"),
                                       ("localhost:5000/trainer", "floating"),
                                       ("us-docker.pkg.dev/p/r/trainer:1.4.2", "tag")])
def test_image_pin(image, pin):
    assert image_pin(image) == pin


def test_pipeline_job_json_is_read(tmp_path):
    spec = yaml.safe_load(_compile(gated, tmp_path / "g.yaml").read_text())
    job = tmp_path / "job.json"
    job.write_text(json.dumps({"displayName": "run", "pipelineSpec": spec}))
    assert load_spec_file(job) is not None
    assert load_spec_file(tmp_path / "g.yaml") is not None


def _audit(root: Path) -> dict:
    return runner.run(config.load(root))


def test_full_audit_of_a_gated_pipeline(tmp_path):
    (tmp_path / "pipelines").mkdir()
    _compile(gated, tmp_path / "pipelines/train.yaml")
    a = _audit(tmp_path)["audits"]
    assert a["pipeline-validates-data"]["score"] == 1.0
    assert a["pipeline-gates-deploy"]["score"] == 1.0
    assert a["pipeline-pinned-images"]["score"] == pytest.approx((1 + 0.5 + 0 + 0) / 4)
    assert a["pipeline-caching"]["scoreDisplayMode"] == "informative"
    assert a["mlts-data-1"]["level"] == "automated"
    assert a["mlts-infra-4"]["level"] == "automated"
    assert a["rule-9"]["score"] == 1.0


def test_ungated_upload_fails_the_gate_check(tmp_path):
    _compile(ungated, tmp_path / "train.yaml")
    a = _audit(tmp_path)["audits"]
    assert a["pipeline-gates-deploy"]["score"] == 0.0
    assert a["pipeline-validates-data"]["score"] == 0.0
    assert a["mlts-infra-4"]["level"] == "none"


def test_pipeline_code_without_a_spec_says_so(tmp_path):
    (tmp_path / "pipe.py").write_text(textwrap.dedent("""
        from kfp import dsl

        @dsl.pipeline(name="p")
        def p():
            pass
    """))
    a = _audit(tmp_path)["audits"]
    assert a["pipeline-gates-deploy"]["scoreDisplayMode"] == "notApplicable"
    assert "no compiled spec" in a["pipeline-gates-deploy"]["explanation"]


def test_no_pipeline_means_not_applicable(tmp_path):
    (tmp_path / "train.py").write_text("print('hi')\n")
    a = _audit(tmp_path)["audits"]
    assert a["pipeline-validates-data"]["scoreDisplayMode"] == "notApplicable"


def test_compile_from_code(tmp_path):
    (tmp_path / "pipe.py").write_text(textwrap.dedent(f"""
        from kfp import dsl

        @dsl.component(base_image="{DIGEST}")
        def train_model(path: str) -> float:
            return 1.0

        @dsl.component(base_image="{DIGEST}")
        def evaluate_model(x: float) -> float:
            return x

        @dsl.component(base_image="{DIGEST}")
        def upload_model(x: float):
            pass

        @dsl.pipeline(name="compiled")
        def train(path: str = "gs://b/x"):
            e = evaluate_model(x=train_model(path=path).output)
            with dsl.If(e.output > 0.5):
                upload_model(x=e.output)
    """))
    (tmp_path / "plumb.toml").write_text(
        f'[pipeline]\ncompile = ["pipe.py:train"]\npython = "{sys.executable}"\n')
    a = _audit(tmp_path)["audits"]
    assert a["pipeline-gates-deploy"]["score"] == 1.0
    assert a["pipeline-pinned-images"]["score"] == 1.0


def test_compile_failure_is_reported(tmp_path):
    (tmp_path / "pipe.py").write_text("raise SystemExit('broken import')\n")
    (tmp_path / "plumb.toml").write_text(
        f'[pipeline]\ncompile = ["pipe.py:train"]\npython = "{sys.executable}"\n')
    a = _audit(tmp_path)["audits"]
    assert a["pipeline-gates-deploy"]["scoreDisplayMode"] == "notApplicable"
    assert "compiling pipe.py:train failed" in a["pipeline-gates-deploy"]["explanation"]
