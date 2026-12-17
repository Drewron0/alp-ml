from __future__ import annotations

import pandas as pd
import pytest

from src.features.insurance_features import INSURANCE_RAW_COLUMNS, InsuranceFeatureEngineer, bmi_category
from src.features.phishing_extractor import (
    PROD_URL_DOM_FEATURES,
    build_phiusiil_feature_frame,
    extract_lexical_features_batch,
    extract_root_domain,
    validate_safe_public_url,
)
from src.features.student_features import STUDENT_RAW_FEATURES, StudentFeatureEngineer


def test_insurance_feature_engineer_interaction():
    df = pd.DataFrame([
        {"age": 40, "sex": "male", "bmi": 34.0, "children": 2, "smoker": "yes", "region": "southeast"},
        {"age": 25, "sex": "female", "bmi": 22.0, "children": 0, "smoker": "no", "region": "northwest"},
    ])[INSURANCE_RAW_COLUMNS]
    out = InsuranceFeatureEngineer().fit_transform(df)
    assert out.loc[0, "is_smoker"] == 1.0
    assert out.loc[1, "is_smoker"] == 0.0
    assert out.loc[0, "age_sq"] == pytest.approx(1600.0)
    assert out.loc[0, "bmi_sq"] == pytest.approx(1156.0)
    assert out.loc[0, "smoker_x_bmi"] == pytest.approx(34.0)
    assert out.loc[1, "smoker_x_bmi"] == pytest.approx(0.0)
    assert bmi_category(34.0).startswith("Obese")
    assert bmi_category(22.0) == "Normal"


def test_student_feature_engineer_imputes_missing():
    df = pd.DataFrame([
        {
            "Hours_Studied": 20, "Attendance": 90, "Parental_Involvement": "High",
            "Access_to_Resources": "Medium", "Extracurricular_Activities": "Yes",
            "Sleep_Hours": 7, "Previous_Scores": 80, "Motivation_Level": "High",
            "Internet_Access": "Yes", "Tutoring_Sessions": 2, "Family_Income": "Medium",
            "Teacher_Quality": None, "School_Type": "Public", "Peer_Influence": "Positive",
            "Physical_Activity": 3, "Learning_Disabilities": "No",
            "Parental_Education_Level": None, "Distance_from_Home": None, "Gender": "Female",
        },
        {
            "Hours_Studied": 12, "Attendance": 65, "Parental_Involvement": "Low",
            "Access_to_Resources": "Low", "Extracurricular_Activities": "No",
            "Sleep_Hours": 5, "Previous_Scores": 58, "Motivation_Level": "Low",
            "Internet_Access": "No", "Tutoring_Sessions": 0, "Family_Income": "Low",
            "Teacher_Quality": "Medium", "School_Type": "Public", "Peer_Influence": "Negative",
            "Physical_Activity": 1, "Learning_Disabilities": "Yes",
            "Parental_Education_Level": "College", "Distance_from_Home": "Far", "Gender": "Male",
        },
    ])[STUDENT_RAW_FEATURES]
    out = StudentFeatureEngineer().fit_transform(df)
    assert out.isna().sum().sum() == 0
    assert out.loc[0, "support_index"] > out.loc[1, "support_index"]
    assert out.loc[1, "equity_barrier_index"] > out.loc[0, "equity_barrier_index"]


def test_phishing_extractor_www_invariant_and_ssrf_blocked():
    urls = pd.Series([
        "https://www.example.com",
        "https://example.com/docs/intro",
    ])
    lex = extract_lexical_features_batch(urls)
    assert lex.loc[0, "host_len_no_www"] == lex.loc[1, "host_len_no_www"]
    assert lex.loc[0, "host_entropy"] == lex.loc[1, "host_entropy"]
    assert extract_root_domain("https://sub.a.example.co.uk/test") == "example.co.uk"

    for bad_url in [
        "http://127.0.0.1:8000/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://192.168.1.1/",
        "file:///etc/passwd",
        "http://localhost/test",
    ]:
        with pytest.raises(ValueError):
            validate_safe_public_url(bad_url)
