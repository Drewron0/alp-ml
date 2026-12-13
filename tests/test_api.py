from __future__ import annotations

from fastapi.testclient import TestClient
from src.api.app import app

client = TestClient(app)


def test_health_and_mlops_endpoints():
    r = client.get("/api/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert all(body["safety_gates"].values())

    r2 = client.get("/api/mlops/summary")
    assert r2.status_code == 200
    m = r2.json()
    assert len(m["mlflow"]["experiments"]) >= 3


def test_insurance_predict_api():
    r = client.post("/api/predict/insurance", json={
        "age": 42, "sex": "female", "bmi": 34.5, "children": 1, "smoker": "yes", "region": "southeast"
    })
    assert r.status_code == 200
    data = r.json()
    assert data["predicted_annual_cost"] > 20000
    assert data["interval_80pct"]["low"] <= data["interval_80pct"]["high"]
    assert len(data["counterfactuals"]) >= 1


def test_student_predict_api():
    r = client.post("/api/predict/student", json={
        "Hours_Studied": 10, "Attendance": 65, "Parental_Involvement": "Low",
        "Access_to_Resources": "Low", "Extracurricular_Activities": "No",
        "Sleep_Hours": 5, "Previous_Scores": 58, "Motivation_Level": "Low",
        "Internet_Access": "No", "Tutoring_Sessions": 0, "Family_Income": "Low",
        "Teacher_Quality": "Low", "School_Type": "Public", "Peer_Influence": "Negative",
        "Physical_Activity": 2, "Learning_Disabilities": "No",
        "Parental_Education_Level": "High School", "Distance_from_Home": "Far", "Gender": "Female",
    })
    assert r.status_code == 200
    data = r.json()
    assert 40 <= data["predicted_exam_score"] <= 100
    assert data["at_risk_alert"] is True
    assert len(data["interventions"]) >= 2


def test_phishing_predict_url_only_and_ssrf_guard():
    r = client.post("/api/predict/phishing", json={
        "url": "https://dorkelo-velzani-mavkori.pages.dev/",
        "fetch_live_dom": False,
    })
    assert r.status_code == 200
    assert r.json()["verdict"] in ("PHISHING", "SUSPICIOUS", "LEGITIMATE")

    r_bad = client.post("/api/predict/phishing", json={
        "url": "http://127.0.0.1:8000/api/health",
        "fetch_live_dom": True,
    })
    assert r_bad.status_code == 400


def test_homepage_ui_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "HealthCost Guard" in r.text
    assert "PhishGuard" in r.text
