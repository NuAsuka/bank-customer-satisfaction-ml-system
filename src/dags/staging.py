import os
from datetime import timedelta

import pendulum
import requests
from airflow.sdk import dag, task

ML_URL = os.environ.get("ML_URL", "http://ml:8000")


def get(path: str) -> dict:
    response = requests.get(f"{ML_URL}{path}", timeout=120)
    response.raise_for_status()
    return response.json()


def post(path: str) -> dict:
    response = requests.post(f"{ML_URL}{path}", timeout=900)
    response.raise_for_status()
    return response.json()


@dag(
    dag_id="staging",
    schedule="*/15 * * * *",
    start_date=pendulum.datetime(2025, 1, 1, tz="Europe/Moscow"),
    catchup=False,
    max_active_runs=1,
    tags=["ml"],
)
def staging():

    @task
    def pending_review() -> list[int]:
        """Порции отзывов в статусе processing."""
        return get("/staging/pending/review")["batch_ids"]

    @task
    def pending_enrichment() -> list[int]:
        """Порции разметки в статусе processing."""
        return get("/staging/pending/enrichment")["batch_ids"]

    @task(retries=1, retry_delay=timedelta(minutes=1))
    def stage_review(batch_review_id: int) -> int:
        """Проверка качества и признаки порции отзывов."""
        post(f"/staging/review/{batch_review_id}")
        return batch_review_id

    @task(retries=1, retry_delay=timedelta(minutes=1))
    def stage_enrichment(batch_enrichment_id: int) -> int:
        """Проверка качества и признаки порции разметки."""
        post(f"/staging/enrichment/{batch_enrichment_id}")
        return batch_enrichment_id

    stage_review.expand(batch_review_id=pending_review())
    stage_enrichment.expand(batch_enrichment_id=pending_enrichment())


staging()
