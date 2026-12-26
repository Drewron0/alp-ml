from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import app, health_service
from src.models.predictor import HealthCostService

client = TestClient(app)


def _reject_non_finite(token: str) -> None:
    raise ValueError(f"Non-standard JSON token forbidden: {token}")


def test_health_mlops_and_real_samples_endpoints():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.headers.get("X-Content-Type-Options") == "nosniff"
    body = json.loads(r.text, parse_constant=_reject_non_finite)
    assert body["status"] == "ok"
    assert body["safety_gates"]["insurance"] is True

    r2 = client.get("/api/mlops/summary")
    assert r2.status_code == 200
    m = json.loads(r2.text, parse_constant=_reject_non_finite)
    assert len(m["model_cards"]["insurance"]["leaderboard"]) == 2
    assert m["mlflow"]["status"] in ("ok", "degraded")

    r3 = client.get("/api/real-samples")
    assert r3.status_code == 200
    rs = r3.json()
    assert len(rs["health"]) == 16
    assert rs["verification_summary"]["health"]["monotonic_check_passed"] is True


def test_insurance_predict_and_compare_api_invariants():
    r = client.post("/api/predict/insurance", json={
        "age": 42, "sex": "female", "bmi": 34.5, "children": 1, "smoker": "yes", "region": "southeast",
    })
    assert r.status_code == 200
    data = json.loads(r.text, parse_constant=_reject_non_finite)
    assert data["predicted_annual_cost"] > 20000
    assert data["baseline_model"] == "Polynomial_Regression"
    assert data["baseline_annual_cost"] > 0
    assert "van Geloven" in data["disclaimer"]
    assert len(data["counterfactuals"]) >= 1

    r_cmp = client.post("/api/compare/insurance", json={
        "profile_a": {"age": 27, "sex": "female", "bmi": 28.0, "children": 1, "smoker": "no", "region": "southeast"},
        "profile_b": {"age": 51, "sex": "female", "bmi": 28.0, "children": 1, "smoker": "no", "region": "southeast"},
    })
    assert r_cmp.status_code == 200
    cmp_data = json.loads(r_cmp.text, parse_constant=_reject_non_finite)
    assert cmp_data["delta_b_minus_a"] > 2000.0
    assert "van Geloven" in cmp_data["disclaimer"]


def test_api_contract_validation_errors_and_security():
    # Reject bool trap, extra keys, float age, XSS categorical, oversized body, wrong verb
    for bad_payload in [
        {"age": True, "sex": "male", "bmi": 24.0, "children": 0, "smoker": "no", "region": "southwest"},
        {"age": 34.5, "sex": "male", "bmi": 24.0, "children": 0, "smoker": "no", "region": "southwest"},
        {"age": 30, "sex": "male", "bmi": 24.0, "children": 0, "smoker": "no", "region": "southwest", "extra_field": 1},
        {"age": 30, "sex": "male", "bmi": 24.0, "children": 0, "smoker": "no", "region": "<img src=x onerror=alert(1)>"},
        {"age": 30, "sex": "male", "bmi": "NaN", "children": 0, "smoker": "no", "region": "southwest"},
    ]:
        res = client.post("/api/predict/insurance", json=bad_payload)
        assert res.status_code == 422

    assert client.get("/api/predict/insurance").status_code == 405
    assert client.post("/api/predict/insurance", content="not-json", headers={"Content-Type": "text/plain"}).status_code == 422

    huge = json.dumps({"age": 30, "sex": "male", "bmi": 24.0, "children": 0, "smoker": "no", "region": "southwest", "pad": "x" * 70000})
    assert client.post("/api/predict/insurance", content=huge, headers={"Content-Type": "application/json"}).status_code == 413


def test_api_returns_503_when_models_missing(monkeypatch, tmp_path: Path):
    empty_service = HealthCostService(model_dir=tmp_path / "missing")
    monkeypatch.setattr("src.api.app.health_service", empty_service)
    r_health = client.get("/api/health")
    r_pred = client.post("/api/predict/insurance", json={
        "age": 30, "sex": "male", "bmi": 24.0, "children": 0, "smoker": "no", "region": "southwest",
    })
    assert r_health.status_code == 503
    assert r_pred.status_code == 503


def test_concurrent_prediction_burst_thread_safety():
    def call_profile(idx: int) -> tuple[bool, float, dict]:
        is_high = idx % 2 == 0
        payload = {
            "age": 45 if is_high else 22,
            "sex": "male",
            "bmi": 38.0 if is_high else 21.0,
            "children": 1,
            "smoker": "yes" if is_high else "no",
            "region": "southeast",
        }
        res = client.post("/api/predict/insurance", json=payload)
        assert res.status_code == 200
        d = res.json()
        assert d["predicted_annual_cost"] > 0
        return is_high, d["predicted_annual_cost"], d["input_echo"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(call_profile, range(24)))

    for is_high, cost, echo in results:
        if is_high:
            assert cost > 25000.0
            assert echo["smoker"] == "yes"
        else:
            assert cost < 10000.0
            assert echo["smoker"] == "no"


def test_homepage_ui_and_legacy_routes():
    r = client.get("/")
    assert r.status_code == 200
    assert "HealthCost Guard" in r.text
    assert "/static/js/main.js" in r.text
    assert "Profil pembanding" in r.text

    r_stu = client.post("/api/predict/student", json={
        "Hours_Studied": 10, "Attendance": 65, "Parental_Involvement": "Low",
        "Access_to_Resources": "Low", "Extracurricular_Activities": "No",
        "Sleep_Hours": 5, "Previous_Scores": 58, "Motivation_Level": "Low",
        "Internet_Access": "No", "Tutoring_Sessions": 0, "Family_Income": "Low",
        "Teacher_Quality": "Low", "School_Type": "Public", "Peer_Influence": "Negative",
        "Physical_Activity": 2, "Learning_Disabilities": "No",
        "Parental_Education_Level": "High School", "Distance_from_Home": "Far", "Gender": "Female",
    })
    assert r_stu.status_code == 200

    r_bad = client.post("/api/predict/phishing", json={
        "url": "http://127.0.0.1:8000/api/health", "fetch_live_dom": True,
    })
    assert r_bad.status_code == 400
