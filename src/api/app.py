from __future__ import annotations

from contextlib import asynccontextmanager
import json
import logging
import sys
import time
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src.api.schemas import CompareProfilesRequest, InsuranceRequest, PhishingRequest, StudentRequest
from src.api.telemetry import telemetry
from src.common.logging_config import configure_logging
from src.common.mlflow_utils import get_mlops_summary, log_profile_comparison
from src.config import MAX_JSON_BODY_BYTES, PATHS, get_cors_origins
from src.features.phishing_extractor import (
    PROD_URL_DOM_FEATURES,
    URL_DEALIASED_FEATURES,
    extract_live_url_and_dom,
)
from src.features.student_features import STUDENT_RAW_FEATURES, compute_student_interventions
from src.models.predictor import HealthCostService, ModelNotReadyError
from src.validation.insurance_validator import DataValidationError

configure_logging()
logger = logging.getLogger(__name__)

if str(PATHS.repo_root) not in sys.path:
    sys.path.insert(0, str(PATHS.repo_root))


class StrictJSONResponse(JSONResponse):
    """Enforce RFC 8259 strict JSON rejecting NaN and Infinity tokens."""

    def render(self, content: Any) -> bytes:
        return json.dumps(
            content,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")


class LegacyDomainCache:
    """Lazy loader preserving optional multi-domain endpoints without blocking HealthCost startup."""

    def __init__(self) -> None:
        self._loaded = False
        self.stu_reg: Any = None
        self.stu_clf: Any = None
        self.stu_persona: Any = None
        self.stu_card: dict[str, Any] = {}
        self.phi_dom: Any = None
        self.phi_url: Any = None
        self.phi_iso: Any = None
        self.phi_tld: dict[str, Any] = {"default_prior": 0.55, "priors": {}}
        self.phi_card: dict[str, Any] = {}

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self.stu_reg = joblib.load(PATHS.models_root / "student" / "champion_regressor.joblib")
        self.stu_clf = joblib.load(PATHS.models_root / "student" / "champion_classifier.joblib")
        self.stu_persona = joblib.load(PATHS.models_root / "student" / "persona_bundle.joblib")
        self.stu_card = json.loads((PATHS.models_root / "student" / "model_card.json").read_text(encoding="utf-8"))
        self.phi_dom = joblib.load(PATHS.models_root / "phishing" / "champion_dom_classifier.joblib")
        self.phi_url = joblib.load(PATHS.models_root / "phishing" / "url_fallback_classifier.joblib")
        self.phi_iso = joblib.load(PATHS.models_root / "phishing" / "zeroday_isolation_forest.joblib")
        self.phi_tld = json.loads((PATHS.models_root / "phishing" / "tld_priors.json").read_text(encoding="utf-8"))
        self.phi_card = json.loads((PATHS.models_root / "phishing" / "model_card.json").read_text(encoding="utf-8"))
        self._loaded = True


health_service = HealthCostService()
legacy_cache = LegacyDomainCache()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    try:
        health_service.ensure_loaded()
    except ModelNotReadyError as exc:
        logger.warning("Startup model readiness warning: %s", exc)
    yield


app = FastAPI(
    title="HealthCost Guard — MLOps Medical Cost Estimator",
    version="2.0.0",
    description="Modular FastAPI + MLflow local simulation service for HealthCost Guard (SDG 3 & SDG 1).",
    default_response_class=StrictJSONResponse,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def security_and_payload_guard(request: Request, call_next) -> Response:
    content_len = request.headers.get("content-length")
    if content_len is not None:
        try:
            if int(content_len) > MAX_JSON_BODY_BYTES:
                return StrictJSONResponse(
                    {"detail": f"Request body exceeds {MAX_JSON_BODY_BYTES} byte limit."},
                    status_code=413,
                )
        except ValueError:
            return StrictJSONResponse({"detail": "Invalid Content-Length header."}, status_code=400)
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


if PATHS.web_dir.exists():
    app.mount("/static", StaticFiles(directory=str(PATHS.web_dir)), name="static")


# Primary HealthCost Guard routes

@app.get("/", response_class=HTMLResponse)
def serve_home() -> Response:
    index_file = PATHS.web_dir / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>HealthCost Guard Local Simulation UI</h1>")
    return FileResponse(index_file)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    try:
        health_service.ensure_loaded()
    except ModelNotReadyError as exc:
        raise HTTPException(
            status_code=503,
            detail={"status": "unavailable", "reason": str(exc)},
        ) from exc

    gates = health_service.card.get("safety_gates", [])
    return {
        "status": "ok",
        "models_loaded": True,
        "champion_model": health_service.card.get("champion_model"),
        "safety_gates": {
            "insurance": all(bool(g.get("passed")) for g in gates),
        },
        "telemetry": telemetry.snapshot(),
    }


@app.get("/api/mlops/summary")
def mlops_summary() -> dict[str, Any]:
    try:
        health_service.ensure_loaded()
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "mlflow": get_mlops_summary(),
        "model_cards": {
            "insurance": health_service.card,
        },
        "telemetry": telemetry.snapshot(),
    }


@app.get("/api/real-samples")
def real_samples() -> dict[str, Any]:
    try:
        health_service.ensure_loaded()
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    hp = PATHS.health_real_profiles_csv
    vp = PATHS.health_real_verified_csv
    vs = PATHS.verification_summary_json

    profiles = pd.read_csv(hp).head(20).to_dict(orient="records") if hp.exists() else []
    verified_rows = pd.read_csv(vp).head(20).to_dict(orient="records") if vp.exists() else []
    summary = json.loads(vs.read_text(encoding="utf-8")) if vs.exists() else None
    return {
        "health": profiles,
        "health_verified": verified_rows,
        "verification_summary": summary,
    }


@app.post("/api/predict/insurance")
def predict_insurance(req: InsuranceRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        result = health_service.predict_profile(req.model_dump())
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.report.to_dict()) from exc

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    telemetry.record(
        "insurance",
        latency_ms,
        result["risk_tier"],
        flagged=(result["risk_tier"] == "CRITICAL"),
    )
    result["latency_ms"] = latency_ms
    return result


@app.post("/api/compare/insurance")
def compare_insurance_profiles(req: CompareProfilesRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        result = health_service.compare_profiles(req.profile_a.model_dump(), req.profile_b.model_dump())
    except ModelNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.report.to_dict()) from exc

    if req.save_simulation:
        result["simulation_run_id"] = log_profile_comparison(result, health_service.card)
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return result


# Optional verification batch & legacy compatibility routes

@app.post("/api/verify/real-batch")
def run_real_batch_verification() -> dict[str, Any]:
    from scripts.verify_real_data import verify_health_real

    health_res = verify_health_real()
    summary = {"health": health_res}
    PATHS.verification_summary_json.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    return summary


@app.post("/api/predict/student")
def predict_student(req: StudentRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    legacy_cache.ensure_loaded()
    prof = req.model_dump()
    df_in = pd.DataFrame([prof])[STUDENT_RAW_FEATURES]
    score = float(np.clip(legacy_cache.stu_reg.predict(df_in)[0], 0.0, 100.0))
    risk_prob = float(legacy_cache.stu_clf.predict_proba(df_in)[:, 1][0])
    thresh = float(legacy_cache.stu_card["tuned_probability_threshold"])
    at_risk = bool(risk_prob >= thresh)
    tier = "AT_RISK_INTERVENTION" if at_risk else ("HIGH_ACHIEVER" if score >= 71.0 else "ON_TRACK")
    fe = legacy_cache.stu_persona["engineer"]
    clusterer = legacy_cache.stu_persona["clusterer"]
    persona_cols = legacy_cache.stu_card["clustering"]["persona_cols"]
    eng_df = fe.transform(df_in)[persona_cols]
    pid = int(clusterer.predict(eng_df)[0])
    pname = legacy_cache.stu_card["clustering"]["persona_names"].get(str(pid), f"Persona {pid}")
    interventions = compute_student_interventions(
        prof, legacy_cache.stu_reg.predict, lambda X_: legacy_cache.stu_clf.predict_proba(X_)[:, 1]
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    telemetry.record("student", latency_ms, tier, flagged=at_risk)
    return {
        "regression_model": legacy_cache.stu_card["regression_champion"],
        "classification_model": legacy_cache.stu_card["classification_champion"],
        "predicted_exam_score": round(score, 2),
        "at_risk_probability": round(risk_prob, 4),
        "at_risk_threshold": thresh,
        "at_risk_alert": at_risk,
        "performance_tier": tier,
        "equity_persona": {"id": pid, "label": pname},
        "support_index": round(float(eng_df["support_index"].iloc[0]), 2),
        "equity_barrier_index": round(float(eng_df["equity_barrier_index"].iloc[0]), 2),
        "feature_weights": legacy_cache.stu_card["feature_weights"],
        "interventions": interventions,
        "latency_ms": latency_ms,
        "input_echo": prof,
    }


@app.post("/api/predict/phishing")
def predict_phishing(req: PhishingRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    legacy_cache.ensure_loaded()
    try:
        ext = extract_live_url_and_dom(
            req.url,
            tld_prior_map=legacy_cache.phi_tld["priors"],
            default_prior=float(legacy_cache.phi_tld["default_prior"]),
            timeout_sec=5.5,
            fetch_dom=req.fetch_live_dom,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    x_url = pd.DataFrame([{c: float(ext.features[c]) for c in URL_DEALIASED_FEATURES}])
    p_legit_url = float(legacy_cache.phi_url.predict_proba(x_url)[:, 1][0])
    zeroday_anomaly = False
    zeroday_score = 0.0
    if ext.waf_phishing_flag:
        p_legit = 0.01
        mode = "WAF_PHISHING_INTERSTITIAL"
        zeroday_anomaly = True
    elif ext.reachable and not ext.bot_blocked and req.fetch_live_dom:
        x_dom = pd.DataFrame([{c: float(ext.features[c]) for c in PROD_URL_DOM_FEATURES}])
        p_legit_dom = float(legacy_cache.phi_dom.predict_proba(x_dom)[:, 1][0])
        zeroday_score = float(legacy_cache.phi_iso.decision_function(x_dom)[0])
        zeroday_anomaly = bool(zeroday_score < 0.0)
        p_legit = 0.85 * p_legit_dom + 0.15 * p_legit_url if ext.features["LineOfCode"] < 50 else p_legit_dom
        mode = "LIVE_URL_PLUS_DOM"
    else:
        p_legit = p_legit_url
        mode = "URL_ONLY_FALLBACK" if not req.fetch_live_dom else (
            "URL_ONLY_BOT_PROTECTED_FALLBACK" if ext.bot_blocked else "URL_ONLY_UNREACHABLE_FALLBACK"
        )

    p_phish = float(np.clip(1.0 - p_legit, 0.0, 1.0))
    verdict = "PHISHING" if p_phish >= 0.65 else ("SUSPICIOUS" if (p_phish >= 0.35 or zeroday_anomaly) else "LEGITIMATE")
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    telemetry.record("phishing", latency_ms, verdict, flagged=(verdict != "LEGITIMATE"))
    return {
        "model": legacy_cache.phi_card["champion_model"],
        "inference_mode": mode,
        "normalized_url": ext.normalized_url,
        "verdict": verdict,
        "phishing_probability": round(p_phish, 4),
        "legitimate_probability": round(1.0 - p_phish, 4),
        "zeroday_anomaly": zeroday_anomaly,
        "zeroday_score": round(zeroday_score, 4),
        "http_status": ext.http_status,
        "reachable": ext.reachable,
        "page_title": ext.page_title,
        "signals": ["Signal summary logged via HealthCost Studio adapter"],
        "feature_weights": legacy_cache.phi_card["feature_weights"][:6],
        "extracted_features": ext.features,
        "latency_ms": latency_ms,
        "error": ext.error,
    }
