from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.schemas import InsuranceRequest, PhishingRequest, StudentRequest
from src.api.telemetry import telemetry
from src.common.mlflow_utils import get_mlops_summary
from src.features.insurance_features import (
    INSURANCE_RAW_COLUMNS,
    InsuranceFeatureEngineer,
    bmi_category,
    compute_insurance_counterfactuals,
)
from src.features.phishing_extractor import (
    PROD_URL_DOM_FEATURES,
    URL_DEALIASED_FEATURES,
    extract_live_url_and_dom,
)
from src.features.student_features import (
    STUDENT_RAW_FEATURES,
    compute_student_interventions,
)


MODELS_DIR = REPO_ROOT / "models"
DATA_REAL_DIR = REPO_ROOT / "data" / "real_verification"
WEB_DIR = REPO_ROOT / "src" / "web"

app = FastAPI(
    title="ImpactML Studio — SDG 3, 4, 9 & 16 Inference Platform",
    version="1.0.0",
    description="Production FastAPI + MLflow backend serving HealthCost Guard, EduEquity Advisor, and PhishGuard Sentinel.",
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class ModelRegistryCache:
    def __init__(self):
        self._loaded = False
        self.ins_reg = None
        self.ins_q10 = None
        self.ins_q90 = None
        self.ins_cluster = None
        self.ins_card: dict[str, Any] = {}

        self.stu_reg = None
        self.stu_clf = None
        self.stu_persona = None
        self.stu_card: dict[str, Any] = {}

        self.phi_dom = None
        self.phi_url = None
        self.phi_iso = None
        self.phi_tld: dict[str, Any] = {"default_prior": 0.55, "priors": {}}
        self.phi_card: dict[str, Any] = {}

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        self.ins_reg = joblib.load(MODELS_DIR / "insurance" / "champion_regressor.joblib")
        self.ins_q10 = joblib.load(MODELS_DIR / "insurance" / "quantile_p10.joblib")
        self.ins_q90 = joblib.load(MODELS_DIR / "insurance" / "quantile_p90.joblib")
        self.ins_cluster = joblib.load(MODELS_DIR / "insurance" / "phenotype_clusterer.joblib")
        self.ins_card = json.loads((MODELS_DIR / "insurance" / "model_card.json").read_text(encoding="utf-8"))

        self.stu_reg = joblib.load(MODELS_DIR / "student" / "champion_regressor.joblib")
        self.stu_clf = joblib.load(MODELS_DIR / "student" / "champion_classifier.joblib")
        self.stu_persona = joblib.load(MODELS_DIR / "student" / "persona_bundle.joblib")
        self.stu_card = json.loads((MODELS_DIR / "student" / "model_card.json").read_text(encoding="utf-8"))

        self.phi_dom = joblib.load(MODELS_DIR / "phishing" / "champion_dom_classifier.joblib")
        self.phi_url = joblib.load(MODELS_DIR / "phishing" / "url_fallback_classifier.joblib")
        self.phi_iso = joblib.load(MODELS_DIR / "phishing" / "zeroday_isolation_forest.joblib")
        self.phi_tld = json.loads((MODELS_DIR / "phishing" / "tld_priors.json").read_text(encoding="utf-8"))
        self.phi_card = json.loads((MODELS_DIR / "phishing" / "model_card.json").read_text(encoding="utf-8"))
        self._loaded = True


cache = ModelRegistryCache()


@app.get("/", response_class=HTMLResponse)
def serve_home():
    index_file = WEB_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>ImpactML Studio API Ready</h1>")
    return FileResponse(index_file)


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    cache.ensure_loaded()
    return {
        "status": "ok",
        "models_loaded": True,
        "safety_gates": {
            "insurance": all(g["passed"] for g in cache.ins_card.get("safety_gates", [])),
            "student": all(g["passed"] for g in cache.stu_card.get("safety_gates", [])),
            "phishing": all(g["passed"] for g in cache.phi_card.get("safety_gates", [])),
        },
        "telemetry": telemetry.snapshot(),
    }


@app.get("/api/mlops/summary")
def mlops_summary() -> dict[str, Any]:
    cache.ensure_loaded()
    return {
        "mlflow": get_mlops_summary(),
        "model_cards": {
            "insurance": cache.ins_card,
            "student": cache.stu_card,
            "phishing": cache.phi_card,
        },
        "telemetry": telemetry.snapshot(),
    }


@app.get("/api/real-samples")
def real_samples() -> dict[str, Any]:
    cache.ensure_loaded()
    out: dict[str, Any] = {}
    hp = DATA_REAL_DIR / "health_real_profiles.csv"
    sp = DATA_REAL_DIR / "student_real_mapped.csv"
    pp = DATA_REAL_DIR / "phishing_real_live_urls.csv"
    vs = DATA_REAL_DIR / "verification_summary.json"
    out["health"] = pd.read_csv(hp).head(10).to_dict(orient="records") if hp.exists() else []
    out["student"] = pd.read_csv(sp).head(12).to_dict(orient="records") if sp.exists() else []
    if pp.exists():
        pdf = pd.read_csv(pp)
        cols = [c for c in ("url", "true_label", "source", "http_status", "page_title", "waf_phishing_flag") if c in pdf.columns]
        # Return mix of legit and phishing
        legit = pdf[pdf["true_label"] == 1][cols].head(6)
        phish = pdf[pdf["true_label"] == 0][cols].head(6)
        out["phishing"] = pd.concat([legit, phish], ignore_index=True).to_dict(orient="records")
    else:
        out["phishing"] = []
    out["verification_summary"] = json.loads(vs.read_text(encoding="utf-8")) if vs.exists() else None
    return out


@app.post("/api/predict/insurance")
def predict_insurance(req: InsuranceRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache.ensure_loaded()
    prof = req.model_dump()
    df_in = pd.DataFrame([prof])[INSURANCE_RAW_COLUMNS]

    pred = float(cache.ins_reg.predict(df_in)[0])
    p10 = float(cache.ins_q10.predict(df_in)[0])
    p90 = float(cache.ins_q90.predict(df_in)[0])
    lo, hi = min(p10, p90, pred), max(p10, p90, pred)

    # Phenotype cluster assignment
    cluster_cols = cache.ins_card["clustering"]["cluster_cols"]
    eng = InsuranceFeatureEngineer().fit_transform(df_in)[cluster_cols]
    cid = int(cache.ins_cluster.predict(eng)[0])
    cname = cache.ins_card["clustering"]["cluster_names"].get(str(cid), f"Cluster {cid}")

    counterfactuals = compute_insurance_counterfactuals(prof, cache.ins_reg.predict)
    risk_tier = "CRITICAL" if (prof["smoker"] == "yes" and prof["bmi"] >= 30.0) else (
        "ELEVATED" if (prof["smoker"] == "yes" or prof["bmi"] >= 30.0 or prof["age"] >= 50) else "LOW"
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    telemetry.record("insurance", latency_ms, risk_tier, flagged=(risk_tier == "CRITICAL"))

    return {
        "model": cache.ins_card["champion_model"],
        "predicted_annual_cost": round(max(500.0, pred), 2),
        "monthly_equivalent": round(max(500.0, pred) / 12.0, 2),
        "interval_80pct": {"low": round(max(400.0, lo), 2), "high": round(hi, 2)},
        "bmi_category": bmi_category(prof["bmi"]),
        "risk_tier": risk_tier,
        "phenotype_cluster": {"id": cid, "label": cname},
        "feature_weights": cache.ins_card["feature_weights"],
        "counterfactuals": counterfactuals,
        "latency_ms": round(latency_ms, 2),
        "input_echo": prof,
    }


@app.post("/api/predict/student")
def predict_student(req: StudentRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache.ensure_loaded()
    prof = req.model_dump()
    df_in = pd.DataFrame([prof])[STUDENT_RAW_FEATURES]

    score = float(np.clip(cache.stu_reg.predict(df_in)[0], 0.0, 100.0))
    risk_prob = float(cache.stu_clf.predict_proba(df_in)[:, 1][0])
    thresh = float(cache.stu_card["tuned_probability_threshold"])
    at_risk = bool(risk_prob >= thresh)

    tier = "AT_RISK_INTERVENTION" if at_risk else ("HIGH_ACHIEVER" if score >= 71.0 else "ON_TRACK")

    # Persona cluster assignment
    fe = cache.stu_persona["engineer"]
    clusterer = cache.stu_persona["clusterer"]
    persona_cols = cache.stu_card["clustering"]["persona_cols"]
    eng_df = fe.transform(df_in)[persona_cols]
    pid = int(clusterer.predict(eng_df)[0])
    pname = cache.stu_card["clustering"]["persona_names"].get(str(pid), f"Persona {pid}")

    interventions = compute_student_interventions(
        prof, cache.stu_reg.predict, lambda X_: cache.stu_clf.predict_proba(X_)[:, 1]
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    telemetry.record("student", latency_ms, tier, flagged=at_risk)

    return {
        "regression_model": cache.stu_card["regression_champion"],
        "classification_model": cache.stu_card["classification_champion"],
        "predicted_exam_score": round(score, 2),
        "at_risk_probability": round(risk_prob, 4),
        "at_risk_threshold": thresh,
        "at_risk_alert": at_risk,
        "performance_tier": tier,
        "equity_persona": {"id": pid, "label": pname},
        "support_index": round(float(eng_df["support_index"].iloc[0]), 2),
        "equity_barrier_index": round(float(eng_df["equity_barrier_index"].iloc[0]), 2),
        "feature_weights": cache.stu_card["feature_weights"],
        "interventions": interventions,
        "latency_ms": round(latency_ms, 2),
        "input_echo": prof,
    }


@app.post("/api/predict/phishing")
def predict_phishing(req: PhishingRequest) -> dict[str, Any]:
    t0 = time.perf_counter()
    cache.ensure_loaded()
    try:
        ext = extract_live_url_and_dom(
            req.url,
            tld_prior_map=cache.phi_tld["priors"],
            default_prior=float(cache.phi_tld["default_prior"]),
            timeout_sec=5.5,
            fetch_dom=req.fetch_live_dom,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    x_url = pd.DataFrame([{c: float(ext.features[c]) for c in URL_DEALIASED_FEATURES}])
    p_legit_url = float(cache.phi_url.predict_proba(x_url)[:, 1][0])

    zeroday_anomaly = False
    zeroday_score = 0.0
    if ext.waf_phishing_flag:
        p_legit = 0.01
        mode = "WAF_PHISHING_INTERSTITIAL"
        zeroday_anomaly = True
    elif ext.reachable and not ext.bot_blocked and req.fetch_live_dom:
        x_dom = pd.DataFrame([{c: float(ext.features[c]) for c in PROD_URL_DOM_FEATURES}])
        p_legit_dom = float(cache.phi_dom.predict_proba(x_dom)[:, 1][0])
        zeroday_score = float(cache.phi_iso.decision_function(x_dom)[0])
        zeroday_anomaly = bool(zeroday_score < 0.0)
        p_legit = 0.85 * p_legit_dom + 0.15 * p_legit_url if ext.features["LineOfCode"] < 50 else p_legit_dom
        mode = "LIVE_URL_PLUS_DOM"
    else:
        p_legit = p_legit_url
        mode = "URL_ONLY_FALLBACK" if not req.fetch_live_dom else (
            "URL_ONLY_BOT_PROTECTED_FALLBACK" if ext.bot_blocked else "URL_ONLY_UNREACHABLE_FALLBACK"
        )

    p_phish = float(np.clip(1.0 - p_legit, 0.0, 1.0))
    if p_phish >= 0.65:
        verdict = "PHISHING"
    elif p_phish >= 0.35 or zeroday_anomaly:
        verdict = "SUSPICIOUS"
    else:
        verdict = "LEGITIMATE"

    # Human-readable rationale signals
    signals = []
    if ext.waf_phishing_flag:
        signals.append("Cloudflare/WAF explicitly flagged target page as suspected phishing")
    if ext.features["is_paas_host"] > 0:
        signals.append("Hosted on free PaaS/static cloud subdomain frequently abused in campaigns")
    if ext.features["brand_in_subdomain_or_path"] > 0:
        signals.append("Impersonated brand/auth keyword detected outside registered root domain")
    if ext.features["is_ip"] > 0:
        signals.append("Raw IPv4 host instead of domain name")
    if ext.features["has_obfuscation"] > 0:
        signals.append("URL contains @ or percent-hex character obfuscation")
    if ext.reachable and not ext.bot_blocked:
        if ext.features["HasPasswordField"] > 0 and ext.features["NoOfSelfRef"] < 3:
            signals.append("Credential password input present on sparse standalone page")
        if ext.features["HasCopyrightInfo"] > 0 and ext.features["HasSocialNet"] > 0 and ext.features["NoOfSelfRef"] >= 10:
            signals.append("Rich legitimate DOM footprint (copyright, social graph, internal links)")
    if zeroday_anomaly:
        signals.append("Isolation Forest flagged DOM/lexical signature outside normal web baseline")
    if not signals:
        signals.append("Lexical and structural signals align with baseline profile")

    latency_ms = (time.perf_counter() - t0) * 1000.0
    telemetry.record("phishing", latency_ms, verdict, flagged=(verdict != "LEGITIMATE"))

    return {
        "model": cache.phi_card["champion_model"],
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
        "signals": signals,
        "feature_weights": cache.phi_card["feature_weights"][:6],
        "extracted_features": ext.features,
        "latency_ms": round(latency_ms, 2),
        "error": ext.error,
    }


@app.post("/api/verify/real-batch")
def run_real_batch_verification() -> dict[str, Any]:
    from scripts.verify_real_data import verify_health_real, verify_student_real, verify_phishing_real
    summary = {
        "health": verify_health_real(),
        "student": verify_student_real(),
        "phishing": verify_phishing_real(),
    }
    (DATA_REAL_DIR / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
