"""Run the reviewed pipeline every Monday at 06:00 UTC."""

from google.cloud import aiplatform

job = aiplatform.PipelineJob(
    display_name="churn-train-weekly",
    template_path="pipelines/churn_train.yaml",
    parameter_values={"source": "gs://acme-churn/train.csv",
                      "holdout": "gs://acme-churn/holdout.csv",
                      "endpoint": "projects/acme-ml/locations/us-central1/endpoints/42"},
)
job.create_schedule(display_name="churn-weekly", cron="0 6 * * 1")
