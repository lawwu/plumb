"""Churn training on Vertex AI Pipelines.

    python pipeline.py      # compiles both pipelines into pipelines/

`churn_train` is the reviewed pipeline: validate, train, evaluate, and upload and
deploy only if the evaluation passes. `churn_retrain_fast` is a shortcut someone
added for urgent refreshes; it skips validation and the quality gate.
"""

from kfp import compiler, dsl

PY = "python:3.11-slim"
TRAINER = "us-docker.pkg.dev/acme-ml/churn/trainer:latest"
MIN_AUC = 0.70


# pandas reads gs:// paths (see schedule.py) through gcsfs.
@dsl.component(base_image=PY, packages_to_install=["pandera==0.20.4", "pandas==2.2.3",
                                                   "gcsfs==2024.10.0"])
def validate_data(source: str) -> str:
    import pandas as pd
    import pandera as pa

    df = pd.read_csv(source)
    schema = pa.DataFrameSchema({"tenure_months": pa.Column(int, pa.Check.ge(0))})
    schema.validate(df, lazy=True)
    return source


@dsl.component(base_image=TRAINER)
def train_model(source: str, model: dsl.Output[dsl.Model]):
    from churn.train import fit_and_save

    fit_and_save(source, model.path)


@dsl.component(base_image=TRAINER)
def evaluate_model(model: dsl.Input[dsl.Model], holdout: str) -> float:
    from churn.evaluate import auc_on

    return auc_on(model.path, holdout)


@dsl.component(base_image=PY, packages_to_install=["google-cloud-aiplatform==1.71.1"])
def upload_model(model: dsl.Input[dsl.Model]) -> str:
    from google.cloud import aiplatform

    return aiplatform.Model.upload(
        display_name="churn", artifact_uri=model.uri.rsplit("/", 1)[0],
        serving_container_image_uri=(
            "us-docker.pkg.dev/vertex-ai/prediction/xgboost-cpu.2-1:latest"),
    ).resource_name


@dsl.component(base_image=PY, packages_to_install=["google-cloud-aiplatform==1.71.1"])
def deploy_model(model_name: str, endpoint: str):
    from google.cloud import aiplatform

    aiplatform.Model(model_name).deploy(endpoint=aiplatform.Endpoint(endpoint),
                                        traffic_percentage=10)


@dsl.pipeline(name="churn-train")
def churn_train(source: str, holdout: str, endpoint: str):
    checked = validate_data(source=source)
    trained = train_model(source=checked.output)
    trained.set_caching_options(False)
    auc = evaluate_model(model=trained.outputs["model"], holdout=holdout)
    with dsl.If(auc.output >= MIN_AUC, name="auc-gate"):
        uploaded = upload_model(model=trained.outputs["model"])
        deploy_model(model_name=uploaded.output, endpoint=endpoint)


@dsl.pipeline(name="churn-retrain-fast")
def churn_retrain_fast(source: str, endpoint: str):
    trained = train_model(source=source)
    uploaded = upload_model(model=trained.outputs["model"])
    deploy_model(model_name=uploaded.output, endpoint=endpoint)


if __name__ == "__main__":
    compiler.Compiler().compile(churn_train, "pipelines/churn_train.yaml")
    compiler.Compiler().compile(churn_retrain_fast, "pipelines/churn_retrain_fast.yaml")
