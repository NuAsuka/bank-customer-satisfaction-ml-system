import numpy as np
import pandas as pd
from psycopg2.extras import execute_values
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .db import read_frame

NEGATIVE = "Негативный"
WORKING_THRESHOLD = 0.42


def to_binary(labels) -> np.ndarray:
    return np.asarray([1 if str(value).strip() == NEGATIVE else 0 for value in labels])


def evaluate(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f2": float(fbeta_score(y_true, y_pred, beta=2, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "negative_share": float(np.mean(y_true)),
    }


def baseline_majority(y_true) -> dict:
    y_true = np.asarray(y_true).astype(int)
    share = float(np.mean(y_true))
    prob = np.full(len(y_true), share)
    return evaluate(y_true, prob)


def baseline_length(lengths, y_true) -> dict:
    lengths = np.asarray(lengths, dtype=float)
    y_true = np.asarray(y_true).astype(int)
    threshold = float(np.median(lengths))
    prob = (lengths > threshold).astype(float)
    scores = evaluate(y_true, prob)
    scores["threshold"] = threshold
    return scores


def summarize(folds: list[dict], keys=("roc_auc", "pr_auc", "f2", "precision", "recall", "brier", "negative_share")) -> dict:
    summary = {}
    for key in keys:
        values = np.asarray([fold[key] for fold in folds], dtype=float)
        summary[f"{key}_mean"] = float(values.mean())
        summary[f"{key}_std"] = float(values.std(ddof=0))
    return summary


def _scalar(conn, query: str, params=()) -> int:
    with conn.cursor() as cur:
        cur.execute(query, params)
        return int(cur.fetchone()[0])


QUARANTINE_REASONS = {
    "пустой текст": "quarantine_empty_text",
    "текст короче 20 символов": "quarantine_short_text",
    "повтор текста": "quarantine_duplicate_text",
    "дата не разобрана": "quarantine_date_parse",
    "дата в будущем": "quarantine_date_future",
    "дата старше 3 лет": "quarantine_date_old",
    "площадка вне справочника": "quarantine_source_unknown",
    "отзыв не найден в raw.review": "quarantine_review_missing",
    "продукт вне справочника": "quarantine_product_unknown",
    "эмоция вне справочника": "quarantine_emotion_unknown",
}
QUARANTINE_OTHER = "quarantine_other"


def _optional_scalar(conn, query: str, params=()) -> int | None:
    with conn.cursor() as cur:
        cur.execute(query, params)
        row = cur.fetchone()
        return int(row[0]) if row and row[0] is not None else None


def _psi(expected, actual, eps: float = 1e-4) -> float:
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = np.clip(expected, eps, None)
    actual = np.clip(actual, eps, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def _psi_numeric(reference, current, bins: int = 10) -> float:
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    if reference.size < 2 or current.size == 0:
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    expected, _ = np.histogram(reference, bins=edges)
    actual, _ = np.histogram(current, bins=edges)
    return _psi(expected / expected.sum(), actual / actual.sum())


def _psi_categorical(reference, current) -> float:
    reference = pd.Series(reference).astype(str)
    current = pd.Series(current).astype(str)
    if reference.empty or current.empty:
        return 0.0
    categories = sorted(set(reference.unique()) | set(current.unique()))
    expected = reference.value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy()
    actual = current.value_counts(normalize=True).reindex(categories, fill_value=0).to_numpy()
    return _psi(expected, actual)


def _word_counts(values) -> np.ndarray:
    return np.asarray([len(str(value).split()) for value in values], dtype=float)


def _quarantine_counts(conn, batch_review_id: int, batch_enrichment_id: int | None) -> dict:
    counts = {name: 0 for name in set(QUARANTINE_REASONS.values()) | {QUARANTINE_OTHER}}
    sources = [("quarantine.review", "batch_review_id", batch_review_id)]
    if batch_enrichment_id is not None:
        sources.append(("quarantine.review_enrichment", "batch_enrichment_id", batch_enrichment_id))
    for table, column, batch_id in sources:
        frame = read_frame(
            conn,
            f"SELECT reason_text, count(*) AS n FROM {table} WHERE {column} = %s GROUP BY reason_text",
            (batch_id,),
        )
        for reason, number in zip(frame["reason_text"], frame["n"]):
            name = QUARANTINE_REASONS.get(str(reason).strip(), QUARANTINE_OTHER)
            counts[name] += int(number)
    return counts


def compute_batch_metrics(
    conn,
    batch_review_id: int,
    model_version: str,
    threshold: float = WORKING_THRESHOLD,
) -> list[tuple[str, str, float]]:
    """
    Расчёт ключевых показателей порции: предметная область, данные, модель.
    Возвращает список троек (показатель, уровень, значение).
    """
    rows_loaded = _scalar(conn, "SELECT count(*) FROM raw.review WHERE batch_review_id = %s", (batch_review_id,))
    rows_clean = _scalar(
        conn, "SELECT count(*) FROM staging.review_clean WHERE batch_review_id = %s", (batch_review_id,)
    )
    rows_quarantine = _scalar(
        conn, "SELECT count(*) FROM quarantine.review WHERE batch_review_id = %s", (batch_review_id,)
    )
    enrichment_id = _optional_scalar(
        conn,
        "SELECT max(batch_enrichment_id) FROM staging.training_set WHERE batch_review_id = %s",
        (batch_review_id,),
    )
    predictions = read_frame(
        conn,
        """
        SELECT p.review_emotion_prob, p.review_emotion_predict, t.review_emotion
          FROM staging.ml_predictions p
          LEFT JOIN staging.training_set t
                 ON t.id_client = p.id_client
                AND t.review_dttm = p.review_dttm
         WHERE p.batch_review_id = %s
           AND p.model_version = %s
        """,
        (batch_review_id, model_version),
    )

    count = len(predictions)
    probabilities = predictions["review_emotion_prob"].astype(float).to_numpy()
    predicted = predictions["review_emotion_predict"].astype(str).to_numpy()
    negative_share = float(np.mean(predicted == NEGATIVE)) if count else 0.0
    mean_probability = float(probabilities.mean()) if count else 0.0
    quarantine_share = rows_quarantine / rows_loaded if rows_loaded else 0.0

    previous = read_frame(
        conn,
        """
        SELECT value
          FROM staging.metrics_history
         WHERE metric = 'negative_share'
           AND batch_review_id = (
               SELECT max(batch_review_id) FROM etl.review_batches WHERE batch_review_id < %s
           )
        """,
        (batch_review_id,),
    )

    reference = read_frame(
        conn,
        "SELECT review_source, review_text FROM staging.review_clean "
        "WHERE batch_review_id = (SELECT min(batch_review_id) FROM staging.review_clean)",
    )
    current = read_frame(
        conn,
        "SELECT review_source, review_text FROM staging.review_clean WHERE batch_review_id = %s",
        (batch_review_id,),
    )
    psi_platform = _psi_categorical(reference["review_source"], current["review_source"])
    psi_words = _psi_numeric(_word_counts(reference["review_text"]), _word_counts(current["review_text"]))

    labels = predictions["review_emotion"]
    known = labels.notna() & (labels.astype(str).str.strip() != "")
    labeled = predictions.loc[known]

    metrics = [
        ("predictions", "business", float(count)),
        ("negative_share", "business", negative_share),
        ("mean_probability", "business", mean_probability),
        ("rows_loaded", "data", float(rows_loaded)),
        ("rows_clean", "data", float(rows_clean)),
        ("rows_quarantine", "data", float(rows_quarantine)),
        ("quarantine_share", "data", quarantine_share),
        ("labeled_rows", "data", float(len(labeled))),
        ("labeled_share", "data", len(labeled) / count if count else 0.0),
        ("psi_platform", "data", psi_platform),
        ("psi_words", "data", psi_words),
    ]
    if len(previous):
        metrics.append(("negative_share_delta", "business", negative_share - float(previous.iloc[0, 0])))

    counts = _quarantine_counts(conn, batch_review_id, enrichment_id)
    metrics.extend((name, "data", float(value)) for name, value in counts.items())

    if len(labeled):
        y_true = to_binary(labeled["review_emotion"])
        y_prob = labeled["review_emotion_prob"].astype(float).to_numpy()
        scores = evaluate(y_true, y_prob, threshold=threshold)
        actual_share = float(np.mean(y_true))
        predicted_share = float(np.mean(y_prob >= threshold))
        metrics.extend(
            [
                ("roc_auc", "model", scores["roc_auc"]),
                ("pr_auc", "model", scores["pr_auc"]),
                ("f2", "model", scores["f2"]),
                ("precision", "model", scores["precision"]),
                ("recall", "model", scores["recall"]),
                ("brier", "model", scores["brier"]),
                ("actual_negative_share", "model", actual_share),
                ("predicted_negative_share", "model", predicted_share),
                ("share_gap", "model", abs(predicted_share - actual_share)),
            ]
        )
    return metrics


def save_metrics(
    conn,
    batch_review_id: int,
    metrics: list[tuple[str, str, float]],
    model_version: str | None = None,
) -> int:
    """
    Запись показателей в историю. Повторный вызов для той же порции
    заменяет снимок показателей, а не добавляет новые строки.
    """
    rows = [
        (batch_review_id, name, level, float(value), model_version)
        for name, level, value in metrics
        if value == value
    ]
    with conn.cursor() as cur:
        cur.execute("DELETE FROM staging.metrics_history WHERE batch_review_id = %s", (batch_review_id,))
        if rows:
            execute_values(
                cur,
                """
                INSERT INTO staging.metrics_history
                    (batch_review_id, metric, level, value, model_version)
                VALUES %s
                ON CONFLICT (batch_review_id, metric) DO UPDATE
                   SET level = EXCLUDED.level,
                       value = EXCLUDED.value,
                       model_version = EXCLUDED.model_version,
                       calculated_at = now()
                """,
                rows,
                page_size=100,
            )
    conn.commit()
    return len(rows)
