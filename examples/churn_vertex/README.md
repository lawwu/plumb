# churn_vertex

A project whose training runs on Vertex AI Pipelines. It has only the pipeline code
and its compiled specs: no data or model, so plumb's data and model checks are not
applicable here and the pipeline checks do the work.

- `pipeline.py` defines two KFP pipelines. `python pipeline.py` compiles them into
  `pipelines/`.
- `churn-train` is the reviewed pipeline: validate the data with pandera, train,
  evaluate, then upload and deploy only inside `dsl.If(auc >= 0.70)`.
- `churn-retrain-fast` is a shortcut someone added for urgent refreshes. It skips the
  validation and the gate.
- `schedule.py` schedules `churn-train` weekly.

```bash
uv run plumb audit examples/churn_vertex
```

plumb reports: 1 of 2 training steps validated, 2 of 4 upload/deploy steps gated (the
shortcut's two are not), a trainer image tagged `:latest`, and caching on for three
steps: the reviewed pipeline's validation and evaluation, and the shortcut's training. The weekly schedule counts as automated evidence for
Monitor 4.
