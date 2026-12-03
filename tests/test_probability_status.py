import hashlib
import json

import app as app_module


HAZARDS = ["tornado", "significant_tornado", "severe_wind", "severe_hail"]


def test_probability_status_is_not_trained_without_metrics(monkeypatch, tmp_path):
    monkeypatch.setenv("PROBABILITY_MODEL_DIR", str(tmp_path))
    result = app_module.probability_status()

    assert result["status"] == "not_trained"
    assert result["operational"] is False
    assert result["target_probability_display_range"] == [1, 90]
    assert result["label_quality_required"] == "quality_controlled"


def test_research_artifacts_never_become_operational_automatically(monkeypatch, tmp_path):
    monkeypatch.setenv("PROBABILITY_MODEL_DIR", str(tmp_path))
    metrics = {
        "operational_status": "research_only",
        "dataset_rows": 1000,
        "dataset_cases": 100,
        "dataset_label_quality": "quality_controlled only",
        "models": {
            hazard: {"status": "trained_research_baseline", "brier_score": 0.08}
            for hazard in HAZARDS
        },
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    for hazard in HAZARDS:
        (tmp_path / f"{hazard}.joblib").write_bytes(b"research artifact")

    result = app_module.probability_status()

    assert result["status"] == "research_candidate"
    assert result["operational"] is False
    assert set(result["trained_hazards"]) == set(HAZARDS)


def test_operational_status_requires_matching_explicit_approval(monkeypatch, tmp_path):
    monkeypatch.setenv("PROBABILITY_MODEL_DIR", str(tmp_path))
    metrics = {
        "operational_status": "validated",
        "dataset_rows": 1000,
        "dataset_cases": 100,
        "dataset_label_quality": "quality_controlled only",
        "models": {
            hazard: {"status": "trained_research_baseline", "brier_score": 0.08}
            for hazard in HAZARDS
        },
    }
    metrics_bytes = json.dumps(metrics, indent=2).encode("utf-8")
    metrics_path = tmp_path / "metrics.json"
    metrics_path.write_bytes(metrics_bytes)
    for hazard in HAZARDS:
        (tmp_path / f"{hazard}.joblib").write_bytes(b"validated artifact")
    approval = {
        "approved": True,
        "metrics_sha256": hashlib.sha256(metrics_bytes).hexdigest(),
        "approved_by": "test-admin",
        "approved_at": "2026-12-03T00:00:00Z",
    }
    (tmp_path / "approval.json").write_text(json.dumps(approval))

    result = app_module.probability_status()

    assert result["status"] == "operational"
    assert result["operational"] is True
    assert result["required_before_activation"] == []
