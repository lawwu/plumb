"""Checks on compiled Vertex AI / Kubeflow pipeline graphs.

These read the pipeline's structure; they don't run it. A step's role (validates
data, trains, evaluates, uploads, deploys) is inferred from its names, and
every check lists the steps it matched so a misread role is visible.
"""

from __future__ import annotations

import re

from plumb.audits.base import NotApplicable, Product, audit, table
from plumb.gatherers.pipeline import Pipelines, gate_status, image_pin


def _pipelines(a) -> Pipelines:
    pl: Pipelines = a["pipeline"]
    if pl.pipelines:
        return pl
    parts = []
    if pl.uncompiled:
        parts.append(f"KFP pipeline code at {', '.join(pl.uncompiled[:3])} but no compiled "
                     "spec: add the compiled YAML to the repo, or set [pipeline] spec or "
                     "compile in plumb.toml")
    parts += pl.errors[:2]
    raise NotApplicable("; ".join(parts) or "no compiled pipeline spec")


CHANNEL = re.compile(r"inputs\.parameter_values\['pipelinechannel--(.+?)-([A-Za-z_]\w*)'\]")


def _condition(expr: str) -> str:
    """KFP's condition text, readable: evaluate-model.Output >= 0.7."""
    return CHANNEL.sub(lambda m: f"{m.group(1)}.{m.group(2)}", expr)


def _names(steps) -> str:
    return ", ".join(s.name for s in steps) or "–"


@audit("pipeline-validates-data", "The pipeline validates data before training",
       "MLTS Data 1 and Monitor 2: a step that checks the training data against a schema or "
       "expectations runs upstream of every training step, so bad data stops the run instead "
       "of becoming a model. Steps are recognized by name (validate data, schema, "
       "expectations, TFDV, pandera, Great Expectations).",
       ["pipeline"], failure_title="Training runs on unvalidated data", group="pipeline",
       refs=["mlts-data-1"])
def _validates(a, s):
    pl = _pipelines(a)
    rows, ok = [], 0
    for p in pl.pipelines:
        for t in p.with_role("train"):
            checks = [u for u in p.upstream_of(t) if "validate_data" in u.roles]
            ok += bool(checks)
            rows.append({"pipeline": p.name, "step": t.label, "validated_by": _names(checks)})
    if not rows:
        raise NotApplicable("no training step recognized in the pipeline")
    score = ok / len(rows)
    return Product(score, "numeric",
                   f"{ok} of {len(rows)} training steps run after a data-validation step",
                   table([("pipeline", "Pipeline"), ("step", "Training step"),
                          ("validated_by", "Validated upstream by")], rows))


@audit("pipeline-gates-deploy", "Evaluation gates model upload and deployment",
       "MLTS Infra 4 and Rule #9: every step that uploads (registers) or deploys a model "
       "runs inside a dsl.If whose condition reads an evaluation step's output. An upload "
       "that merely comes after evaluation scores ½: it is a gate only if the evaluation "
       "step fails the run on a bad model, which plumb can't see inside the step.",
       ["pipeline"], failure_title="A model can be uploaded or deployed without passing "
       "evaluation", group="pipeline", refs=["mlts-infra-4", "rule-9"])
def _gates(a, s):
    pl = _pipelines(a)
    points = {"gated": 1.0, "after-eval": 0.5, "ungated": 0.0}
    rows = []
    for p in pl.pipelines:
        for t in p.with_role("upload") + p.with_role("deploy"):
            status, evals = gate_status(p, t)
            cond = next((_condition(c["expr"]) for c in t.conditions), "–")
            rows.append({"pipeline": p.name, "step": t.label, "status": status,
                         "evaluated_by": _names(evals), "condition": cond[:80]})
    if not rows:
        raise NotApplicable("no upload or deploy step recognized in the pipeline")
    score = sum(points[r["status"]] for r in rows) / len(rows)
    gated = sum(r["status"] == "gated" for r in rows)
    return Product(score, "numeric", f"{gated} of {len(rows)} upload/deploy steps gated by an "
                   "evaluation condition",
                   table([("pipeline", "Pipeline"), ("step", "Step"), ("status", "Gate"),
                          ("evaluated_by", "Evaluated by"), ("condition", "Condition")], rows))


@audit("pipeline-pinned-images", "Pipeline images are pinned by digest",
       "MLTS Infra 1: a rerun is reproducible only if every step runs the same container. "
       "A digest (image@sha256:…) never changes; a version tag can be re-pushed; :latest or "
       "no tag changes whenever someone pushes. Digest 1, version tag ½, floating 0.",
       ["pipeline"], failure_title="Pipeline images can change between runs", group="pipeline",
       refs=["mlts-infra-1"])
def _pinned(a, s):
    pl = _pipelines(a)
    images: dict[str, str] = {}
    for _, step in pl.steps():
        if not step.importer and step.image:
            images[step.image] = image_pin(step.image)
    if not images:
        raise NotApplicable("no container images in the pipeline spec")
    points = {"digest": 1.0, "tag": 0.5, "floating": 0.0}
    score = sum(points[v] for v in images.values()) / len(images)
    counts = {k: sum(v == k for v in images.values()) for k in points}
    rows = sorted(({"image": i, "pin": v} for i, v in images.items()),
                  key=lambda r: points[r["pin"]])
    return Product(score, "numeric",
                   f"{len(images)} images: {counts['digest']} by digest, {counts['tag']} by "
                   f"version tag, {counts['floating']} floating",
                   table([("image", "Image"), ("pin", "Pinned by")], rows))


@audit("pipeline-caching", "Which pipeline steps reuse cached results",
       "Informative. With caching on, a step whose inputs are unchanged returns its previous "
       "output without running. A training or validation step that reads a fixed gs:// path "
       "won't see new data written there. PipelineJob(enable_caching=...) at submit time "
       "overrides what the spec says.",
       ["pipeline"], group="pipeline")
def _caching(a, s):
    pl = _pipelines(a)
    rows = [{"pipeline": p.name, "step": t.label, "roles": ", ".join(sorted(t.roles)) or "–",
             "cache": "on" if t.caching else "off"}
            for p, t in pl.steps() if not t.importer]
    risky = [r for r in rows if r["cache"] == "on"
             and set(r["roles"].split(", ")) & {"train", "validate_data", "evaluate"}]
    disp = (f"caching on for {len(risky)} training, validation or evaluation steps"
            if risky else "caching off for every training, validation and evaluation step")
    return Product(None, "informative", disp,
                   table([("pipeline", "Pipeline"), ("step", "Step"), ("roles", "Roles"),
                          ("cache", "Cache")], rows))
