import os

import pendulum
import requests
from airflow.sdk import dag, task

ML_URL = os.environ.get("ML_URL", "http://ml:8000")


@dag(
    dag_id="retrain",
    schedule=None,
    start_date=pendulum.datetime(2025, 1, 1, tz="Europe/Moscow"),
    catchup=False,
    max_active_runs=1,
    tags=["ml"],
)
def retrain():

    @task(retries=1, retry_delay=300)
    def train_model() -> dict:
        response = requests.post(f"{ML_URL}/retrain", timeout=3600)
        response.raise_for_status()
        return response.json()

    train_model()


retrain()
