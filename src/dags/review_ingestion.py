import os
from datetime import timedelta

import pendulum
import requests
from airflow.sdk import dag, task

ML_URL = os.environ.get("ML_URL", "http://ml:8000")


@dag(
    dag_id="review_ingestion",
    schedule="*/15 * * * *",
    start_date=pendulum.datetime(2025, 1, 1, tz="Europe/Moscow"),
    catchup=False,
    max_active_runs=1,
    doc_md="Загрузка отзывов в raw слой через сервис ml."
)
def review_ingestion():

    @task(retries=1, retry_delay=timedelta(minutes=1))
    def ingest() -> int | None:
        response = requests.post(f"{ML_URL}/ingestion/review", timeout=600)
        response.raise_for_status()
        return response.json()["batch_id"]

    ingest()


review_ingestion()
