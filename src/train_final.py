import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn

from . import experiments
from .models import SEED, make_pipeline

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR / "models"
HOLDEOUT_SHARE = 0.3
ROC_AUC_MIN = 0.95
F2_MIN = 0.95
ROC_AUC_TOLERANCE = 0.01


def next_version(models_dir=MODELS_DIR) -> str:
    directory = Path(models_dir)
    directory.mkdir(parents=True, exist_ok=True)
    numbers = []
    for path in directory.glob("model_v*.joblib"):
        suffix = path.stem.split("_v")[-1]
        if suffix.isdigit():
            numbers.append(int(suffix))
    return f"v{max(numbers, default=0) + 1}"


def train(
    data=None,
    conn=None,
    entry: dict | None = None,
    version: str | None = None,
    models_dir=MODELS_DIR,
    log_path=experiments.LOG_PATH,
    activate: bool = True,
    fit_all: bool = False,
) -> dict:
    if data is None:
        if conn is None:
            raise ValueError("нужны либо данные, либо соединение с базой")
        data = experiments.load_from_db(conn)
    if entry is None:
        entry = experiments.select_best(log_path=log_path)

    df, y = experiments.prepare(data)
    if fit_all:
        n_train = len(df)
    else:
        n_train = experiments.train_size(len(df), entry["cv"]["test_size"])
    X = df[experiments.FEATURES].iloc[:n_train]
    y_train = y[:n_train]

    use_numeric = entry.get("use_numeric", True)
    pipe = make_pipeline(
        entry["family"], text_repr=entry["text_repr"], use_numeric=use_numeric, **(entry["params"] or {})
    )
    pipe.fit(X, y_train)

    version = version or next_version(models_dir)
    directory = Path(models_dir)
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / f"model_{version}.joblib"
    joblib.dump(pipe, artifact)

    meta = {
        "model_version": version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "run_id": entry["run_id"],
        "family": entry["family"],
        "params": entry["params"],
        "text_repr": entry["text_repr"],
        "use_numeric": use_numeric,
        "features": experiments.FEATURES,
        "n_train": int(n_train),
        "n_test": int(len(df) - n_train),
        "seed": SEED,
        "sklearn_version": sklearn.__version__,
        "cv": entry.get("cv"),
        "roc_auc_mean": entry.get("roc_auc_mean"),
        "roc_auc_std": entry.get("roc_auc_std"),
        "pr_auc_mean": entry.get("pr_auc_mean"),
        "f2_mean": entry.get("f2_mean"),
        "brier_mean": entry.get("brier_mean"),
        "artifact": artifact.name,
    }
    (directory / f"model_{version}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if activate:
        set_current(version, models_dir)
    return meta


def set_current(version: str, models_dir=MODELS_DIR) -> dict:
    """Переключение указателя действующей модели с запоминанием предыдущей версии."""
    directory = Path(models_dir)
    artifact = directory / f"model_{version}.joblib"
    meta_path = directory / f"model_{version}.json"
    if not artifact.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"нет файлов модели {version}")
    pointer = directory / "current.json"
    previous = None
    if pointer.is_file():
        old = json.loads(pointer.read_text(encoding="utf-8"))
        if old.get("model_version") != version:
            previous = {
                "model_version": old.get("model_version"),
                "artifact": old.get("artifact"),
                "meta": old.get("meta"),
            }
    current = {
        "model_version": version,
        "artifact": artifact.name,
        "meta": meta_path.name,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }
    if previous is not None:
        current["previous"] = previous
    pointer.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
    return current


def decide_replacement(candidate: dict, current: dict) -> dict:
    """
    Решение о замене действующей модели по правилу раздела 5.2.
    Оба набора показателей посчитаны на отложенной части последней порции.
    """
    reasons = []
    if candidate["roc_auc"] < ROC_AUC_MIN:
        reasons.append(f"ROC-AUC претендента ниже {ROC_AUC_MIN}")
    if candidate["f2"] < F2_MIN:
        reasons.append(f"F2-мера претендента ниже {F2_MIN}")
    if candidate["roc_auc"] < current["roc_auc"] - ROC_AUC_TOLERANCE:
        reasons.append("ROC-AUC претендента хуже действующей модели более чем на 0,01")
    if candidate["share_gap"] > current["share_gap"]:
        reasons.append("расхождение долей у претендента больше, чем у действующей модели")
    return {"accepted": not reasons, "reasons": reasons}
