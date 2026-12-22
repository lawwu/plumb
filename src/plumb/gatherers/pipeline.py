"""Read compiled Kubeflow Pipelines (KFP v2) specs: the graph Vertex AI Pipelines runs.

A Vertex AI pipeline is written with the KFP SDK and compiled to a PipelineSpec
(YAML, or JSON inside a PipelineJob). The compiled spec is the real graph: every
step, its container image, what it depends on, which steps run only under a
``dsl.If`` condition, and whether caching is on. Reading it is stronger evidence
than matching names in source code, and needs no cloud credentials.

Specs come from three places, in this order:

- ``[pipeline] spec = ["pipelines/train.yaml"]`` in plumb.toml;
- ``[pipeline] compile = ["src/pipe.py:train_pipeline"]``: plumb compiles the
  pipeline function in a subprocess, with the project's own Python
  (``.venv/bin/python`` if it exists, or ``[pipeline] python``), which must have
  ``kfp`` installed. Compiling imports the project's code, which runs it: as
  with loading a model, audit only projects you trust;
- any YAML or JSON file in the repo that parses as a PipelineSpec.

Each step is given roles from its display name, component name, Python function
name and, for Google Cloud Pipeline Components, its launcher module: validates
data, trains, evaluates, uploads (registers) or deploys. Roles are heuristics
and every check shows which steps it matched, so a misread is visible.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from plumb.gatherers.base import Gatherer

MAX_SPEC_BYTES = 5_000_000
SPEC_EXT = {".yaml", ".yml", ".json"}
PIPELINE_DECORATOR = re.compile(r"^\s*@(?:kfp\.)?(?:dsl\.)?pipeline\b", re.MULTILINE)

# Patterns over "display name | component | function | launcher module", lowercased.
ROLES: dict[str, re.Pattern] = {
    "evaluate": re.compile(r"eval|metric|assess|score[_-]?model|model[_-]?(valid|quality|check)"
                           r"|validate[_-]?model|model_evaluation|compare[_-]?model"),
    "validate_data": re.compile(r"(data|schema|input|feature|example)s?[_ -]?valid|validat\w*[_ -]?"
                                r"(data|schema|input|feature)|schema[_-]?check|expectation"
                                r"|great_expectations|tfdv|pandera|data[_-]?quality"
                                r"|examplevalidator|statisticsgen|data[_-]?check"),
    "train": re.compile(r"train|(?<![a-z])fit(?![a-z])|tun(e|ing)|hyperparam|custom_job"
                        r"|customtrainingjob|automl"),
    "upload": re.compile(r"upload|regist|push(er)?(?![a-z])|export[_-]?model|model[_-]?export"
                         r"|model\.upload_model"),
    "deploy": re.compile(r"deploy|(?<![a-z])serv(e|ing)(?![a-z])"),
}
GCPC_LAUNCHER = re.compile(r"google_cloud_pipeline_components\.[\w.]+")


@dataclass
class Step:
    id: str  # path of task keys through nested DAGs, e.g. "condition-1/upload-model"
    name: str  # display name (taskInfo.name)
    component: str
    function: str | None
    launcher: str | None  # Google Cloud Pipeline Components module, if any
    image: str | None
    importer: bool
    caching: bool
    upstream: set[str] = field(default_factory=set)  # direct dependencies (step or DAG ids)
    conditions: list[dict[str, Any]] = field(default_factory=list)  # from enclosing dsl.If
    roles: set[str] = field(default_factory=set)

    @property
    def label(self) -> str:
        return self.name if self.name == self.component.removeprefix("comp-") else \
            f"{self.name} ({self.component.removeprefix('comp-')})"


@dataclass
class Pipeline:
    name: str
    source: str  # repo path of the spec, or "compiled from path.py:fn"
    steps: dict[str, Step]
    ancestors: dict[str, set[str]] = field(default_factory=dict)

    def with_role(self, role: str) -> list[Step]:
        return [s for s in self.steps.values() if role in s.roles]

    def upstream_of(self, step: Step) -> list[Step]:
        return [self.steps[i] for i in self.ancestors.get(step.id, ()) if i in self.steps]


@dataclass
class Pipelines:
    pipelines: list[Pipeline]
    uncompiled: list[str] = field(default_factory=list)  # "path:line" of @dsl.pipeline code
    errors: list[str] = field(default_factory=list)

    def steps(self):
        for p in self.pipelines:
            for s in p.steps.values():
                yield p, s


def as_spec(doc: Any) -> dict[str, Any] | None:
    """The PipelineSpec inside a parsed file, or None if this isn't one."""
    if not isinstance(doc, dict):
        return None
    if "pipelineSpec" in doc and isinstance(doc["pipelineSpec"], dict):  # a PipelineJob
        doc = doc["pipelineSpec"]
    if isinstance(doc.get("root"), dict) and "pipelineInfo" in doc and "components" in doc:
        return doc
    return None


def parse_spec(spec: dict[str, Any], source: str) -> Pipeline:
    components = spec.get("components", {})
    executors = spec.get("deploymentSpec", {}).get("executors", {})
    steps: dict[str, Step] = {}
    dag_members: dict[str, list[str]] = {}  # DAG task id -> every step id inside it

    def walk(dag: dict[str, Any], prefix: str, inherited_up: set[str], conds: list[dict]):
        tasks = dag.get("tasks", {})
        members = []
        for key, task in tasks.items():
            tid = f"{prefix}{key}"
            up = {f"{prefix}{d}" for d in task.get("dependentTasks", [])}
            for kind in ("artifacts", "parameters"):
                for inp in task.get("inputs", {}).get(kind, {}).values():
                    for ref in ("taskOutputArtifact", "taskOutputParameter"):
                        producer = (inp.get(ref) or {}).get("producerTask")
                        if producer:
                            up.add(f"{prefix}{producer}")
            up |= inherited_up
            comp_name = task.get("componentRef", {}).get("name", "")
            comp = components.get(comp_name, {})
            name = task.get("taskInfo", {}).get("name", key)
            my_conds = list(conds)
            cond = task.get("triggerPolicy", {}).get("condition")
            if cond:
                producers = set()
                for inp in task.get("inputs", {}).get("parameters", {}).values():
                    p = (inp.get("taskOutputParameter") or {}).get("producerTask")
                    if p:
                        producers.add(f"{prefix}{p}")
                my_conds.append({"name": name, "expr": cond, "producers": producers})
            if "dag" in comp:  # dsl.If / ParallelFor / a nested pipeline
                inner = walk(comp["dag"], f"{tid}/", up, my_conds)
                dag_members[tid] = inner
                members += inner
                continue
            exe = executors.get(comp.get("executorLabel", ""), {})
            container = exe.get("container", {})
            argv = " ".join(map(str, container.get("command", []) + container.get("args", [])))
            fn = re.search(r"--function_to_execute\s+(\w+)", argv)
            launcher = GCPC_LAUNCHER.search(argv)
            # The compiled spec omits enableCache when it is false (protobuf default).
            caching = task.get("cachingOptions", {}).get("enableCache", False)
            steps[tid] = Step(tid, name, comp_name, fn.group(1) if fn else None,
                              launcher.group(0) if launcher else None, container.get("image"),
                              "importer" in exe, bool(caching), up, my_conds)
            members.append(tid)
        return members

    walk(spec.get("root", {}).get("dag", {}), "", set(), [])
    # A dependency on a DAG task (a condition block) means every step inside it.
    for s in steps.values():
        expanded = set()
        for u in s.upstream:
            expanded |= set(dag_members.get(u, [u]))
        s.upstream = expanded
        for c in s.conditions:
            c["producers"] = {m for p in c["producers"] for m in dag_members.get(p, [p])}
        text = " | ".join(filter(None, [s.name, s.component.removeprefix("comp-"), s.function,
                                        s.launcher])).lower()
        s.roles = {role for role, rx in ROLES.items() if rx.search(text)}
        if "evaluate" in s.roles:
            s.roles.discard("validate_data")  # "validate model" is evaluation
        if s.importer:
            s.roles.clear()
    ancestors = {}
    for sid, step in steps.items():
        seen, stack = set(), list(step.upstream)
        while stack:
            u = stack.pop()
            if u in seen or u not in steps:
                continue
            seen.add(u)
            stack += steps[u].upstream
        ancestors[sid] = seen
    return Pipeline(spec.get("pipelineInfo", {}).get("name", "?"), source, steps, ancestors)


def load_spec_file(path: Path) -> dict[str, Any] | None:
    if path.stat().st_size > MAX_SPEC_BYTES:
        return None
    text = path.read_text(errors="ignore")
    if "pipelineInfo" not in text:
        return None
    try:
        doc = json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    except (ValueError, yaml.YAMLError):
        return None
    return as_spec(doc)


COMPILE_SCRIPT = """
import importlib.util, sys
from kfp import compiler
path, fn, out = sys.argv[1:4]
sys.path.insert(0, ".")
spec = importlib.util.spec_from_file_location("plumb_pipeline_module", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
compiler.Compiler().compile(getattr(mod, fn), out)
"""


def compile_pipeline(root: Path, target: str, python: str, out: Path) -> None:
    path, _, fn = target.partition(":")
    if not fn:
        raise ValueError(f"[pipeline] compile entries are 'path.py:function', got {target!r}")
    r = subprocess.run([python, "-c", COMPILE_SCRIPT, path, fn, str(out)], cwd=root,
                       capture_output=True, text=True, timeout=300, check=False)
    if r.returncode != 0:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["no output"]
        raise RuntimeError(f"compiling {target} failed: {tail[0]}")


class PipelineGatherer(Gatherer):
    name = "pipeline"

    def gather(self, settings, artifacts) -> Pipelines | None:
        pc = settings.pipeline
        root: Path = settings.root
        repo = artifacts.get("repo")
        found = Pipelines([])
        seen: set[str] = set()

        for p in pc.spec:
            spec = load_spec_file(p)
            rel = _rel(p, root)
            if spec is None:
                found.errors.append(f"{rel} is not a compiled KFP pipeline spec")
                continue
            found.pipelines.append(parse_spec(spec, rel))
            seen.add(rel)

        if pc.compile:
            python = pc.python or _project_python(root)
            with tempfile.TemporaryDirectory() as tmp:
                for i, target in enumerate(pc.compile):
                    out = Path(tmp) / f"pipeline_{i}.yaml"
                    try:
                        compile_pipeline(root, target, python, out)
                        spec = load_spec_file(out)
                        if spec is None:
                            raise RuntimeError("the compiler wrote no pipeline spec")
                        found.pipelines.append(parse_spec(spec, f"compiled from {target}"))
                    except Exception as e:
                        found.errors.append(f"{type(e).__name__}: {e}")

        if repo is not None and hasattr(repo, "files"):
            for f in repo.files:
                if Path(f).suffix in SPEC_EXT and f not in seen:
                    spec = load_spec_file(root / f)
                    if spec is not None:
                        found.pipelines.append(parse_spec(spec, f))

        code = artifacts.get("code")
        if hasattr(code, "modules"):
            for path, m in code.modules.items():
                hit = PIPELINE_DECORATOR.search(m.source)
                if hit:
                    found.uncompiled.append(f"{path}:{m.source.count(chr(10), 0, hit.start()) + 1}")
        if not found.pipelines and not found.uncompiled and not found.errors:
            return None
        return found


def _rel(p: Path, root: Path) -> str:
    try:
        return p.resolve().relative_to(root).as_posix()
    except ValueError:
        return str(p)


def _project_python(root: Path) -> str:
    for cand in (root / ".venv/bin/python", root / "venv/bin/python"):
        if cand.exists():
            return str(cand)
    return sys.executable


def gate_status(p: Pipeline, step: Step) -> tuple[str, list[Step]]:
    """How an upload or deploy step is held back by evaluation.

    ``gated``: it runs inside a ``dsl.If`` whose condition reads an evaluation
    step's output. ``after-eval``: an evaluation step runs before it, but no
    condition reads the result, so it is a gate only if that step fails the run
    on a bad model (plumb can't see inside it). ``ungated``: no evaluation first.
    """
    evals = [u for u in p.upstream_of(step) if "evaluate" in u.roles]
    for c in step.conditions:
        readers = [p.steps[i] for i in c["producers"] if i in p.steps]
        if any("evaluate" in r.roles for r in readers):
            return "gated", evals
    return ("after-eval" if evals else "ungated"), evals


def image_pin(image: str | None) -> str:
    """``digest`` (immutable), ``tag`` (a version tag, movable) or ``floating``."""
    if not image:
        return "floating"
    if "@sha256:" in image:
        return "digest"
    name = image.rsplit("/", 1)[-1]
    tag = name.partition(":")[2]
    return "tag" if tag and tag != "latest" else "floating"
