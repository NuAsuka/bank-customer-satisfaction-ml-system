"""
HTTP-интерфейс сервиса: предсказание по одному отзыву, текущие показатели
и проверка состояния.

Запуск:
    uvicorn src.api:app --host 0.0.0.0 --port 8000
или
    python -m src.api
"""
from __future__ import annotations

import os
from datetime import datetime
from functools import lru_cache
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Path, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from . import orchestration
from .db import connect, read_frame
from .metrics import WORKING_THRESHOLD
from .predict import NEGATIVE, POSITIVE, load_model
from .quality import MIN_TEXT_LEN, SOURCES

MAX_TEXT_LEN = 5000
LABEL = Literal["Негативный", "Позитивный"]

app = FastAPI(
    title="ML review service",
    version="1.0",
    description="Предсказание эмоции отзыва, показатели последней порции и проверка состояния.",
)


class ReviewRequest(BaseModel):
    id_client: str | None = Field(default=None, max_length=64, description="Идентификатор клиента")
    review_dttm: datetime | None = Field(default=None, description="Дата и время отзыва")
    review_source: str = Field(description="Площадка из справочника")
    review_text: str = Field(description="Текст отзыва")

    @field_validator("review_source")
    @classmethod
    def check_source(cls, value: str) -> str:
        source = value.strip().lower()
        if source not in SOURCES:
            raise ValueError("площадка вне справочника")
        return source

    @field_validator("review_text")
    @classmethod
    def check_text(cls, value: str) -> str:
        text = value.strip()
        if len(text) < MIN_TEXT_LEN:
            raise ValueError(f"текст короче {MIN_TEXT_LEN} символов")
        if len(text) > MAX_TEXT_LEN:
            raise ValueError(f"текст длиннее {MAX_TEXT_LEN} символов")
        return text


class Prediction(BaseModel):
    id_client: str | None = None
    probability: float = Field(ge=0, le=1, description="Вероятность негативной эмоции")
    label: LABEL = Field(description="Предсказанная эмоция")
    model_version: str
    threshold: float


class MetricsResponse(BaseModel):
    batch_review_id: int
    batch: str
    model_version: str
    calculated_at: datetime
    metrics: dict[str, float]


class Health(BaseModel):
    status: str
    model_version: str
    database: str


class IngestionResult(BaseModel):
    batch_id: int | None = None
    file: str | None = None
    rows: int | None = None
    inserted: int | None = None


class PendingResult(BaseModel):
    batch_ids: list[int]


class StageResult(BaseModel):
    batch_id: int
    accepted: int
    rejected: int


@lru_cache(maxsize=1)
def model():
    """Загрузка действующей модели по указателю models/current.json."""
    return load_model()


@app.get("/health", response_model=Health, summary="Проверка состояния сервиса")
def health() -> Health:
    try:
        _, current = model()
    except Exception as error:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "model_version": "unknown", "database": f"модель недоступна: {error}"},
        )
    try:
        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
    except Exception as error:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "model_version": current["model_version"], "database": str(error)},
        )
    return Health(status="ok", model_version=current["model_version"], database="ok")


@app.post("/predict", response_model=Prediction, summary="Эмоция одного отзыва")
def predict(review: ReviewRequest) -> Prediction:
    pipe, current = model()
    frame = pd.DataFrame([{"review_text": review.review_text, "review_source": review.review_source}])
    probability = float(pipe.predict_proba(frame)[0, 1])
    return Prediction(
        id_client=review.id_client,
        probability=round(probability, 5),
        label=NEGATIVE if probability >= WORKING_THRESHOLD else POSITIVE,
        model_version=current["model_version"],
        threshold=WORKING_THRESHOLD,
    )


@app.get("/metrics", response_model=MetricsResponse, summary="Показатели порции")
def metrics(batch_id: int | None = Query(default=None, ge=1, description="Номер порции, по умолчанию последняя")) -> MetricsResponse:
    with connect() as conn:
        if batch_id is None:
            latest = read_frame(conn, "SELECT max(batch_review_id) AS batch_review_id FROM staging.metrics_history")
            if latest.empty or pd.isna(latest.iloc[0]["batch_review_id"]):
                raise HTTPException(status_code=404, detail="история показателей пуста")
            batch_id = int(latest.iloc[0]["batch_review_id"])
        frame = read_frame(
            conn,
            """
            SELECT b.file_name, m.metric, m.value, m.model_version, m.calculated_at
              FROM staging.metrics_history m
              JOIN etl.review_batches b USING (batch_review_id)
             WHERE m.batch_review_id = %s
             ORDER BY m.level, m.metric
            """,
            (batch_id,),
        )
    if frame.empty:
        raise HTTPException(status_code=404, detail=f"для порции {batch_id} показателей нет")
    first = frame.iloc[0]
    return MetricsResponse(
        batch_review_id=batch_id,
        batch=str(first["file_name"]),
        model_version=str(first["model_version"]),
        calculated_at=first["calculated_at"],
        metrics={str(row.metric): float(row.value) for row in frame.itertuples(index=False)},
    )


@app.post("/ingestion/review", response_model=IngestionResult, summary="Приём очередной порции отзывов")
def ingest_review() -> IngestionResult:
    """Берёт первый необработанный файл из data/incoming/features и пишет его в слой raw."""
    return IngestionResult(**orchestration.next_review_batch())


@app.post("/ingestion/enrichment", response_model=IngestionResult, summary="Приём очередной порции разметки")
def ingest_enrichment() -> IngestionResult:
    """Берёт первый необработанный файл из data/incoming/labels и пишет его в слой raw."""
    return IngestionResult(**orchestration.next_enrichment_batch())


@app.get("/staging/pending/{kind}", response_model=PendingResult, summary="Порции, ожидающие обработки")
def staging_pending(kind: Literal["review", "enrichment"]) -> PendingResult:
    return PendingResult(batch_ids=orchestration.pending(kind))


@app.post("/staging/review/{batch_id}", response_model=StageResult, summary="Проверка качества и признаки порции отзывов")
def stage_review(batch_id: int = Path(ge=1)) -> StageResult:
    try:
        return StageResult(**orchestration.stage_review(batch_id))
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))


@app.post("/staging/enrichment/{batch_id}", response_model=StageResult, summary="Проверка качества и признаки порции разметки")
def stage_enrichment(batch_id: int = Path(ge=1)) -> StageResult:
    try:
        return StageResult(**orchestration.stage_enrichment(batch_id))
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error))


@app.post("/retrain", summary="Обучение новой версии модели")
def retrain_model() -> dict:
    try:
        result = orchestration.retrain()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
    model.cache_clear()
    return result


@app.post("/rollback", summary="Откат на предыдущую версию модели")
def rollback_model() -> dict:
    try:
        result = orchestration.rollback()
    except ValueError as error:
        raise HTTPException(status_code=409, detail=str(error))
    model.cache_clear()
    return result



if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
