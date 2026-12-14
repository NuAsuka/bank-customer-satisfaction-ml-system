import pytest
from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)

NEGATIVE_REVIEW = {
    "id_client": "test-0001",
    "review_source": "banki.ru",
    "review_text": "Ужасный банк, списали деньги и не возвращают уже неделю, поддержка не отвечает",
}
POSITIVE_REVIEW = {
    "review_source": "sravni.ru",
    "review_text": "Отличный банк, всё нравится, обслуживание быстрое и удобное, рекомендую",
}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_version"] == "v1"
    assert body["database"] == "ok"


def test_predict_negative():
    response = client.post("/predict", json=NEGATIVE_REVIEW)
    assert response.status_code == 200
    body = response.json()
    assert body["id_client"] == "test-0001"
    assert 0 <= body["probability"] <= 1
    assert body["label"] == "Негативный"
    assert body["model_version"] == "v1"
    assert body["threshold"] == pytest.approx(0.42)


def test_predict_positive():
    response = client.post("/predict", json=POSITIVE_REVIEW)
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "Позитивный"
    assert body["probability"] < 0.42


def test_predict_rejects_short_text_and_unknown_source():
    response = client.post("/predict", json={"review_text": "коротко", "review_source": "неизвестная площадка"})
    assert response.status_code == 422
    fields = {error["loc"][-1] for error in response.json()["detail"]}
    assert fields == {"review_text", "review_source"}


def test_predict_rejects_wrong_type():
    response = client.post("/predict", json={"review_text": 12345, "review_source": "banki.ru"})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][-1] == "review_text"


def test_metrics_latest():
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert body["batch_review_id"] == 5
    assert body["batch"] == "batch_04.csv"
    assert body["model_version"] == "v1"
    assert body["metrics"]["roc_auc"] == pytest.approx(0.99595)
    assert body["metrics"]["negative_share"] == pytest.approx(0.41197)


def test_metrics_unknown_batch():
    response = client.get("/metrics", params={"batch_id": 999})
    assert response.status_code == 404


def test_openapi_docs():
    response = client.get("/openapi.json")
    assert response.status_code == 200
    assert "/predict" in response.json()["paths"]


def test_ingestion_review(monkeypatch):
    monkeypatch.setattr(
        "src.orchestration.next_review_batch",
        lambda: {"batch_id": 7, "file": "batch_05.csv", "rows": 10, "inserted": 9},
    )
    response = client.post("/ingestion/review")
    assert response.status_code == 200
    assert response.json() == {"batch_id": 7, "file": "batch_05.csv", "rows": 10, "inserted": 9}


def test_staging_pending(monkeypatch):
    monkeypatch.setattr("src.orchestration.pending", lambda kind: [2, 3])
    response = client.get("/staging/pending/review")
    assert response.status_code == 200
    assert response.json() == {"batch_ids": [2, 3]}


def test_staging_pending_rejects_unknown_kind():
    response = client.get("/staging/pending/labels")
    assert response.status_code == 422


def test_retrain(monkeypatch):
    monkeypatch.setattr(
        "src.orchestration.retrain",
        lambda: {"model_version": "v2", "n_train": 1000},
    )
    response = client.post("/retrain")
    assert response.status_code == 200
    assert response.json()["model_version"] == "v2"


def test_rollback(monkeypatch):
    monkeypatch.setattr(
        "src.orchestration.rollback",
        lambda: {"model_version": "v1", "previous_version": "v2"},
    )
    response = client.post("/rollback")
    assert response.status_code == 200
    assert response.json()["model_version"] == "v1"


def test_rollback_without_previous(monkeypatch):
    def fail():
        raise ValueError("у действующей модели нет предыдущей версии")

    monkeypatch.setattr("src.orchestration.rollback", fail)
    response = client.post("/rollback")
    assert response.status_code == 409
