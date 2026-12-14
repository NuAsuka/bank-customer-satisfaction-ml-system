from __future__ import annotations

from pathlib import Path
from time import perf_counter

from . import batches, features, load, metrics, predict, quality
from .db import connect
from .runlog import run_step


def labels_for(features_path) -> Path | None:
    """
    Поиск файла разметки с тем же именем рядом с каталогом признаков.
    """
    path = Path(features_path)
    candidate = path.parent.parent / "labels" / path.name
    return candidate if candidate.is_file() else None


def process_batch(
    features_path,
    labels_path=None,
    threshold: float = metrics.WORKING_THRESHOLD,
    models_dir=predict.MODELS_DIR,
) -> dict:
    """
    Обработка одной порции: загрузка, проверки качества, признаки,
    предсказания, показатели и журнал. Повторный запуск для того же
    файла не создаёт дубликатов.
    """
    features_path = Path(features_path)
    if not features_path.is_file():
        raise FileNotFoundError(f"нет файла порции: {features_path}")

    if labels_path is None:
        labels_path = labels_for(features_path)
    else:
        labels_path = Path(labels_path)
        if not labels_path.is_file():
            raise FileNotFoundError(f"нет файла разметки: {labels_path}")

    current = predict.load_current(models_dir)
    version = current["model_version"]
    started = perf_counter()

    with connect() as conn:
        batch_id = batches.register(conn, "review", features_path)
        batches.set_status(conn, "review", batch_id, "processing")
        enrichment_id = None
        labeled = 0
        scored = 0
        saved = 0
        try:
            with run_step(conn, "load", batch_review_id=batch_id) as step:
                result = load.load_reviews(conn, batch_id, features_path)
                step.rows_in = result["rows"]
                step.rows_out = result["inserted"]
                batches.set_status(
                    conn,
                    "review",
                    batch_id,
                    "processing",
                    result["inserted"],
                    result["period_start"],
                    result["period_end"],
                )

            with run_step(conn, "quality", batch_review_id=batch_id) as step:
                accepted, rejected = quality.check_reviews(conn, batch_id)
                step.rows_out = accepted
                step.rows_rejected = rejected

            if accepted == 0:
                batches.set_status(conn, "review", batch_id, "blocked")
                return {
                    "batch_review_id": batch_id,
                    "file": features_path.name,
                    "status": "blocked",
                    "rows_in": result["rows"],
                    "rows_clean": 0,
                    "rows_quarantine": rejected,
                    "seconds": round(perf_counter() - started, 2),
                }

            if labels_path is not None:
                enrichment_id = batches.register(conn, "enrichment", labels_path)
                batches.set_status(conn, "enrichment", enrichment_id, "processing")
                with run_step(conn, "load", batch_enrichment_id=enrichment_id) as step:
                    enrichment = load.load_enrichment(conn, enrichment_id, labels_path)
                    step.rows_in = enrichment["rows"]
                    step.rows_out = enrichment["inserted"]
                    batches.set_status(
                        conn,
                        "enrichment",
                        enrichment_id,
                        "processing",
                        enrichment["inserted"],
                        enrichment["period_start"],
                        enrichment["period_end"],
                    )
                with run_step(conn, "quality", batch_enrichment_id=enrichment_id) as step:
                    labeled, rejected_labels = quality.check_enrichment(conn, enrichment_id)
                    step.rows_out = labeled
                    step.rows_rejected = rejected_labels
                if labeled == 0:
                    batches.set_status(conn, "enrichment", enrichment_id, "blocked")

            with run_step(conn, "features", batch_review_id=batch_id) as step:
                step.rows_out = features.build(conn, batch_review_id=batch_id)

            with run_step(conn, "scoring", batch_review_id=batch_id, model_version=version) as step:
                scored = predict.predict_batch(
                    conn, batch_id, models_dir=models_dir, threshold=threshold
                )
                step.rows_out = scored

            with run_step(conn, "kpi", batch_review_id=batch_id, model_version=version) as step:
                values = metrics.compute_batch_metrics(conn, batch_id, version, threshold=threshold)
                saved = metrics.save_metrics(conn, batch_id, values, version)
                step.rows_out = saved

            batches.set_status(conn, "review", batch_id, "done")
            if enrichment_id is not None and labeled:
                batches.set_status(conn, "enrichment", enrichment_id, "done")
        except Exception:
            batches.set_status(conn, "review", batch_id, "failed")
            if enrichment_id is not None:
                batches.set_status(conn, "enrichment", enrichment_id, "failed")
            raise

    return {
        "batch_review_id": batch_id,
        "batch_enrichment_id": enrichment_id,
        "file": features_path.name,
        "status": "ok",
        "model_version": version,
        "rows_in": result["rows"],
        "rows_inserted": result["inserted"],
        "rows_clean": accepted,
        "rows_quarantine": rejected,
        "predictions": scored,
        "metrics": saved,
        "seconds": round(perf_counter() - started, 2),
    }
