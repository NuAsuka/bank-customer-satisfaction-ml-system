import json

from src import train_final


def scores(roc_auc=0.99, f2=0.98, share_gap=0.01):
    return {"roc_auc": roc_auc, "f2": f2, "share_gap": share_gap}


def test_replacement_accepted_when_candidate_not_worse():
    decision = train_final.decide_replacement(
        scores(roc_auc=0.985, share_gap=0.005),
        scores(),
    )
    assert decision["accepted"] is True
    assert decision["reasons"] == []


def test_replacement_rejected_by_roc_auc_drop():
    decision = train_final.decide_replacement(
        scores(roc_auc=0.97),
        scores(roc_auc=0.99),
    )
    assert decision["accepted"] is False
    assert "ROC-AUC" in decision["reasons"][0]


def test_replacement_rejected_by_share_gap():
    decision = train_final.decide_replacement(
        scores(share_gap=0.02),
        scores(share_gap=0.01),
    )
    assert decision["accepted"] is False
    assert "расхождение" in decision["reasons"][0]


def test_pointer_keeps_previous_version(tmp_path):
    for version in ("v1", "v2"):
        (tmp_path / f"model_{version}.joblib").write_bytes(b"")
        (tmp_path / f"model_{version}.json").write_text(
            json.dumps({"model_version": version}), encoding="utf-8"
        )
    train_final.set_current("v1", tmp_path)
    forward = train_final.set_current("v2", tmp_path)
    assert forward["model_version"] == "v2"
    assert forward["previous"]["model_version"] == "v1"
    back = train_final.set_current("v1", tmp_path)
    assert back["model_version"] == "v1"
    assert back["previous"]["model_version"] == "v2"


def test_replacement_accepted_on_equal_share_gap():
    decision = train_final.decide_replacement(
        scores(roc_auc=0.997, f2=0.99, share_gap=0.01),
        scores(share_gap=0.01),
    )
    assert decision["accepted"] is True
