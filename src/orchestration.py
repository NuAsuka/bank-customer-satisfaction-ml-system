"""
Шаги обработки, которые сервис выполняет по запросу оркестратора:
приём порции, слой staging и переобучение.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import pandas as pd

from . import batches, experiments, features, load, metrics, predict, quality, train_final
from .db import connect, read_frame
from .runlog import run_step

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_DIR / "data"))
FEATURES_DIR = DATA_DIR / "incoming" / "features"
LABELS_DIR = DATA_DIR / "incoming" / "labels"
SKIP_STATUSES = ("processing", "done")
KINDS = ("review", "enrichment")


def next_review_batch(directory: Path = FEATURES_DIR) -> dict:
    """Приём первого необработанного файла отзывов и запись его в слой raw."""
    with connect() as conn:
        for path in batches.incoming(directory):
            found = batches.lookup(conn, "review", path)
            if found is not None and found[1] in SKIP_STATUSES:
                continue
            batch_id = found[0] if found else batches.register(conn, "review", path)
            with run_step(conn, "load", batch_review_id=batch_id) as step:
                result = load.load_reviews(conn, batch_id, path)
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
            return {
                "batch_id": batch_id,
                "file": path.name,
                "rows": result["rows"],
                "inserted": result["inserted"],
            }
    return {"batch_id": None, "file": None, "rows": None, "inserted": None}


def next_enrichment_batch(directory: Path = LABELS_DIR) -> dict:
    """Приём первого необработанного файла разметки и запись его в слой raw."""
    with connect() as conn:
        for path in batches.incoming(directory):
            review = batches.by_name(conn, "review", path.name)
            if review is None or review[1] not in SKIP_STATUSES:
                continue
            found = batches.lookup(conn, "enrichment", path)
            if found is not None and found[1] in SKIP_STATUSES:
                continue
            batch_id = found[0] if found else batches.register(conn, "enrichment", path)
            with run_step(conn, "load", batch_enrichment_id=batch_id) as step:
                result = load.load_enrichment(conn, batch_id, path)
                step.rows_in = result["rows"]
                step.rows_out = result["inserted"]
                batches.set_status(
                    conn,
                    "enrichment",
                    batch_id,
                    "processing",
                    result["inserted"],
                    result["period_start"],
                    result["period_end"],
                )
            return {
                "batch_id": batch_id,
                "file": path.name,
                "rows": result["rows"],
                "inserted": result["inserted"],
            }
    return {"batch_id": None, "file": None, "rows": None, "inserted": None}


def pending(kind: str) -> list[int]:
    """Ключи порций в статусе processing, ожидающих обработки в staging."""
    if kind not in KINDS:
        raise ValueError(f"неизвестный тип порции: {kind}")
    with connect() as conn:
        return batches.by_status(conn, kind, "processing")


def stage_review(batch_review_id: int) -> dict:
    """Проверка качества и сборка признаков для порции отзывов."""
    with connect() as conn:
        with run_step(conn, "quality", batch_review_id=batch_review_id) as step:
            accepted, rejected = quality.check_reviews(conn, batch_review_id)
            step.rows_out = accepted
            step.rows_rejected = rejected
        with run_step(conn, "features", batch_review_id=batch_review_id) as step:
            step.rows_out = features.build(conn, batch_review_id=batch_review_id)
        batches.set_status(conn, "review", batch_review_id, "done")
    return {"batch_id": batch_review_id, "accepted": accepted, "rejected": rejected}


def stage_enrichment(batch_enrichment_id: int) -> dict:
    """Проверка качества разметки и добавление её в обучающую выборку."""
    with connect() as conn:
        with run_step(conn, "quality", batch_enrichment_id=batch_enrichment_id) as step:
            accepted, rejected = quality.check_enrichment(conn, batch_enrichment_id)
            step.rows_out = accepted
            step.rows_rejected = rejected
        with run_step(conn, "features", batch_enrichment_id=batch_enrichment_id) as step:
            step.rows_out = features.build(conn, batch_enrichment_id=batch_enrichment_id)
        batches.set_status(conn, "enrichment", batch_enrichment_id, "done")
    return {"batch_id": batch_enrichment_id, "accepted": accepted, "rejected": rejected}


def _holdout(conn) -> tuple[pd.DataFrame, int | None]:
    """Последние 30 процентов размеченных записей последней порции."""
    latest = read_frame(
        conn,
        """
        SELECT max(batch_review_id) AS batch_review_id
          FROM staging.training_set
         WHERE review_emotion IS NOT NULL
        """,
    )
    if latest.empty or pd.isna(latest.iloc[0]["batch_review_id"]):
        return pd.DataFrame(), None
    batch_id = int(latest.iloc[0]["batch_review_id"])
    frame = read_frame(
        conn,
        """
        SELECT id_client, review_dttm, review_source, review_text, review_emotion
          FROM staging.training_set
         WHERE review_emotion IS NOT NULL
           AND batch_review_id = %s
         ORDER BY review_dttm
        """,
        (batch_id,),
    )
    rows = int(len(frame) * train_final.HOLDEOUT_SHARE)
    return frame.tail(rows).reset_index(drop=True), batch_id


def _scores(pipe, frame: pd.DataFrame, labels, threshold: float) -> dict:
    """ROC-AUC, F2-мера и расхождение прогнозной и фактической доли негатива."""
    probabilities = pipe.predict_proba(frame)[:, 1]
    values = metrics.evaluate(labels, probabilities, threshold=threshold)
    predicted_share = float(pd.Series(probabilities >= threshold).mean())
    return {
        "roc_auc": values["roc_auc"],
        "f2": values["f2"],
        "share_gap": abs(predicted_share - values["negative_share"]),
    }


def retrain() -> dict:
    """Обучение претендента и решение о замене модели по правилу раздела 5.2."""
    version = train_final.next_version()
    pointer = predict.load_current()
    previous_meta = json.loads(
        (train_final.MODELS_DIR / pointer["meta"]).read_text(encoding="utf-8")
    )
    entry = {
        "run_id": previous_meta.get("run_id"),
        "family": previous_meta["family"],
        "params": previous_meta.get("params"),
        "text_repr": previous_meta.get("text_repr"),
        "use_numeric": previous_meta.get("use_numeric", True),
        "cv": previous_meta.get("cv") or {"scheme": "TimeSeriesSplit", "test_size": 0.2},
    }
    with connect() as conn:
        holdout, batch_id = _holdout(conn)
        if holdout.empty:
            raise ValueError("в staging.training_set нет размеченных записей")
        data = experiments.load_from_db(conn)
        keys = set(zip(holdout["id_client"], holdout["review_dttm"]))
        mask = pd.Series(list(zip(data["id_client"], data["review_dttm"]))).isin(keys).to_numpy()
        with run_step(conn, "train", model_version=version) as step:
            result = train_final.train(
                data=data[~mask],
                entry=entry,
                version=version,
                activate=False,
                fit_all=True,
            )
            step.rows_in = result["n_train"]
            step.rows_out = result["n_train"]

    frame = holdout[["review_text", "review_source"]].copy()
    frame["review_text"] = frame["review_text"].astype(str).str.strip()
    frame["review_source"] = (
        frame["review_source"].fillna("нет").astype(str).str.strip().str.lower()
    )
    labels = metrics.to_binary(holdout["review_emotion"])
    candidate = _scores(
        joblib.load(train_final.MODELS_DIR / f"model_{version}.joblib"),
        frame,
        labels,
        metrics.WORKING_THRESHOLD,
    )
    current_pipe, pointer = predict.load_model()
    previous_model = {
        "model_version": pointer["model_version"],
        **_scores(current_pipe, frame, labels, metrics.WORKING_THRESHOLD),
    }
    decision = train_final.decide_replacement(candidate, previous_model)

    meta_path = train_final.MODELS_DIR / f"model_{version}.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.update(
        {
            "base_version": previous_model["model_version"],
            "holdout": {"batch_review_id": batch_id, "rows": int(len(holdout))},
            "candidate": candidate,
            "previous_model": previous_model,
            "accepted": decision["accepted"],
            "reasons": decision["reasons"],
        }
    )
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if decision["accepted"]:
        train_final.set_current(version)

    return {
        "model_version": version if decision["accepted"] else previous_model["model_version"],
        "candidate_version": version,
        "accepted": decision["accepted"],
        "previous_version": previous_model["model_version"],
        "n_train": result["n_train"],
        "holdout": {"batch_review_id": batch_id, "rows": int(len(holdout))},
        "candidate": candidate,
        "previous_model": previous_model,
        "rule": {
            "roc_auc_min": train_final.ROC_AUC_MIN,
            "f2_min": train_final.F2_MIN,
            "roc_auc_tolerance": train_final.ROC_AUC_TOLERANCE,
        },
        "reasons": decision["reasons"],
    }


def rollback() -> dict:
    """Откат указателя действующей модели на предыдущую версию."""
    with connect() as conn:
        pointer = predict.load_current()
        previous = pointer.get("previous")
        if not previous:
            raise ValueError("у действующей модели нет предыдущей версии")
        target = previous["model_version"]
        with run_step(conn, "rollback", model_version=target):
            train_final.set_current(target)
    return {
        "model_version": target,
        "previous_version": pointer["model_version"],
        "artifact": previous.get("artifact"),
        "meta": previous.get("meta"),
    }
