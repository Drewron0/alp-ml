from __future__ import annotations

import json
from pathlib import Path
import sqlite3

import joblib
import numpy as np
import pandas as pd
import pytest

from src.common.mlflow_utils import get_mlops_summary
from src.common.safety import (
    check_generalization_gap,
    check_monotonic_pair,
    check_no_nan_inf,
    check_quantile_calibration,
    regression_subgroup_audit,
)
from src.config import INSURANCE_RAW_COLUMNS, PATHS
from src.features.student_features import STUDENT_RAW_FEATURES
from src.models.predictor import HealthCostService, ModelNotReadyError


def test_all_model_cards_and_safety_gates_pass():
    for domain in ("insurance", "student", "phishing"):
        card_path = PATHS.models_root / domain / "model_card.json"
        assert card_path.exists(), f"Missing model_card.json for {domain}"
        card = json.loads(card_path.read_text(encoding="utf-8"))
        gates = card.get("safety_gates", [])
        assert len(gates) >= 3
        for g in gates:
            assert g["passed"], f"Safety gate failed in {domain}: {g}"

    ins_card = json.loads((PATHS.insurance_model_dir / "model_card.json").read_text(encoding="utf-8"))
    assert ins_card["production_ready"] is True
    assert len(ins_card["leaderboard"]) == 9
    assert ins_card["raw_baseline_metrics"]["model"] == "OLS_RawBaseline"
    assert ins_card["metrics"]["cv_rmse"] < ins_card["raw_baseline_metrics"]["cv_rmse"] - 1000.0
    assert ins_card["tuning_child_runs_total"] >= 35
    assert len(ins_card["clustering"]["kmeans_sweep"]) == 5
    assert (PATHS.insurance_model_dir / "dbscan_kdistance.png").exists()
    assert ins_card["dataset"]["deduplicated_rows"] == 1337


def test_insurance_counterfactual_monotonicity_and_ood_cluster():
    reg = joblib.load(PATHS.insurance_model_dir / "champion_regressor.joblib")
    cluster_bundle = joblib.load(PATHS.insurance_model_dir / "phenotype_clusterer.joblib")

    df = pd.DataFrame([
        {"age": 40, "sex": "male", "bmi": 23.0, "children": 1, "smoker": "no", "region": "southeast"},
        {"age": 40, "sex": "male", "bmi": 35.0, "children": 1, "smoker": "yes", "region": "southeast"},
    ])[list(INSURANCE_RAW_COLUMNS)]
    preds = reg.predict(df)
    assert preds[1] > preds[0] + 15000.0

    # Extreme extrapolation profile triggers DBSCAN distance OOD flag cleanly
    ood_df = pd.DataFrame([
        {"age": 99, "sex": "female", "bmi": 64.0, "children": 12, "smoker": "yes", "region": "northwest"}
    ])
    cohort = cluster_bundle.assess_profile(ood_df)
    assert cohort["is_density_outlier"] is True
    assert cohort["nearest_neighbor_distance"] > cohort["dbscan_eps_limit"]


def test_safety_gates_fail_when_poisoned():
    # Overfit and underfit gap failures
    assert check_generalization_gap("overfit", 0.96, 0.86, max_gap=0.06, min_test_score=0.84).passed is False
    assert check_generalization_gap("underfit", 0.80, 0.79, max_gap=0.06, min_test_score=0.84).passed is False

    # Monotonicity violation
    low_df = pd.DataFrame([{"age": 28, "sex": "female", "bmi": 22.5, "children": 0, "smoker": "no", "region": "southwest"}])
    high_df = pd.DataFrame([{"age": 28, "sex": "female", "bmi": 35.0, "children": 0, "smoker": "yes", "region": "southwest"}])
    assert check_monotonic_pair("flat", lambda X_: np.full(len(X_), 5000.0), low_df, high_df, min_delta=15000.0).passed is False

    # Non-finite poison
    assert check_no_nan_inf("nan_trap", lambda X_: np.array([1000.0, np.inf]), pd.concat([low_df, high_df])).passed is False

    # Calibration outside binomial 95% bounds (75%-85%) fails strictly
    y = np.arange(1, 21, dtype=float)
    assert check_quantile_calibration("low_cov", y, y + 10.0, y + 20.0)[0].passed is False
    assert check_quantile_calibration("high_cov", y, np.zeros(20), np.full(20, 1e6))[0].passed is False
    assert check_quantile_calibration("border_low_65", y, np.where(y <= 13, 0.0, 100.0), np.where(y <= 13, 50.0, 101.0))[0].passed is False
    assert check_quantile_calibration("border_high_90", y, np.where(y <= 18, 0.0, 100.0), np.where(y <= 18, 50.0, 101.0))[0].passed is False


def test_fairness_audit_single_sample_slice_finite_json():
    meta = pd.DataFrame([{"region": "northeast"}, {"region": "southeast"}, {"region": "southeast"}])
    rows = regression_subgroup_audit(meta, "region", np.array([5000.0, 8000.0, 9000.0]), np.array([5000.0, 8100.0, 8900.0]))
    encoded = json.dumps(rows, allow_nan=False)
    assert "northeast" in encoded


def test_tampered_gate_blocks_service_and_corrupt_mlflow_degrades_gracefully(tmp_path: Path):
    # Tampered model card must block HealthCostService
    bad_dir = tmp_path / "bad_models"
    bad_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("champion_regressor.joblib", "quantile_p10.joblib", "quantile_p90.joblib", "phenotype_clusterer.joblib"):
        (bad_dir / fname).write_bytes((PATHS.insurance_model_dir / fname).read_bytes())
    card = json.loads((PATHS.insurance_model_dir / "model_card.json").read_text(encoding="utf-8"))
    card["safety_gates"][0]["passed"] = False
    (bad_dir / "model_card.json").write_text(json.dumps(card), encoding="utf-8")

    svc = HealthCostService(model_dir=bad_dir)
    with pytest.raises(ModelNotReadyError):
        svc.ensure_loaded()

    # Corrupt SQLite MLflow store returns degraded diagnostic rather than crashing
    corrupt_db = tmp_path / "corrupt.db"
    corrupt_db.write_bytes(b"not a valid sqlite database bytes")
    summary = get_mlops_summary(tracking_uri_override=f"sqlite:///{corrupt_db.as_posix()}")
    assert summary["status"] == "degraded"
    assert summary["experiments"] == []


def test_student_prediction_bounds_and_monotonicity():
    reg = joblib.load(PATHS.models_root / "student" / "champion_regressor.joblib")
    clf = joblib.load(PATHS.models_root / "student" / "champion_classifier.joblib")
    df = pd.DataFrame([
        {
            "Hours_Studied": 6, "Attendance": 60, "Parental_Involvement": "Low",
            "Access_to_Resources": "Low", "Extracurricular_Activities": "No",
            "Sleep_Hours": 5, "Previous_Scores": 54, "Motivation_Level": "Low",
            "Internet_Access": "No", "Tutoring_Sessions": 0, "Family_Income": "Low",
            "Teacher_Quality": "Low", "School_Type": "Public", "Peer_Influence": "Negative",
            "Physical_Activity": 1, "Learning_Disabilities": "Yes",
            "Parental_Education_Level": "High School", "Distance_from_Home": "Far", "Gender": "Male",
        },
        {
            "Hours_Studied": 30, "Attendance": 98, "Parental_Involvement": "High",
            "Access_to_Resources": "High", "Extracurricular_Activities": "Yes",
            "Sleep_Hours": 8, "Previous_Scores": 92, "Motivation_Level": "High",
            "Internet_Access": "Yes", "Tutoring_Sessions": 3, "Family_Income": "High",
            "Teacher_Quality": "High", "School_Type": "Private", "Peer_Influence": "Positive",
            "Physical_Activity": 4, "Learning_Disabilities": "No",
            "Parental_Education_Level": "Postgraduate", "Distance_from_Home": "Near", "Gender": "Female",
        },
    ])[STUDENT_RAW_FEATURES]
    scores = reg.predict(df)
    risks = clf.predict_proba(df)[:, 1]
    assert scores[1] > scores[0] + 8.0
    assert risks[0] > risks[1]
