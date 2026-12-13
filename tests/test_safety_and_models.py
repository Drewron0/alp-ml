from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from src.features.insurance_features import INSURANCE_RAW_COLUMNS
from src.features.student_features import STUDENT_RAW_FEATURES

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = REPO_ROOT / "models"


def test_all_model_cards_and_safety_gates_pass():
    for domain in ("insurance", "student", "phishing"):
        card_path = MODELS_DIR / domain / "model_card.json"
        assert card_path.exists(), f"Missing model_card.json for {domain}"
        card = json.loads(card_path.read_text(encoding="utf-8"))
        gates = card.get("safety_gates", [])
        assert len(gates) >= 3
        for g in gates:
            assert g["passed"], f"Safety gate failed in {domain}: {g}"


def test_insurance_counterfactual_monotonicity():
    reg = joblib.load(MODELS_DIR / "insurance" / "champion_regressor.joblib")
    df = pd.DataFrame([
        {"age": 40, "sex": "male", "bmi": 23.0, "children": 1, "smoker": "no", "region": "southeast"},
        {"age": 40, "sex": "male", "bmi": 35.0, "children": 1, "smoker": "yes", "region": "southeast"},
    ])[INSURANCE_RAW_COLUMNS]
    preds = reg.predict(df)
    assert preds[1] > preds[0] + 15000.0


def test_student_prediction_bounds_and_monotonicity():
    reg = joblib.load(MODELS_DIR / "student" / "champion_regressor.joblib")
    clf = joblib.load(MODELS_DIR / "student" / "champion_classifier.joblib")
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
