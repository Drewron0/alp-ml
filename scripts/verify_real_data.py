from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import INSURANCE_RAW_COLUMNS, PATHS
from src.features.phishing_extractor import PROD_URL_DOM_FEATURES, URL_DEALIASED_FEATURES
from src.features.student_features import STUDENT_RAW_FEATURES
from src.models.quantile_guard import format_prediction_interval
from src.validation.insurance_validator import validate_inference_dataframe

DATA_DIR = PATHS.real_verification_dir
MODELS_DIR = PATHS.models_root


def verify_health_real() -> dict:
    """Run qualitative behavioral monotonicity sanity check on CDC BRFSS 2020 profiles (no real charges)."""
    df = pd.read_csv(PATHS.health_real_profiles_csv)
    X_clean, _ = validate_inference_dataframe(df[list(INSURANCE_RAW_COLUMNS)], allow_extra_columns=False)
    reg = joblib.load(PATHS.insurance_model_dir / "champion_regressor.joblib")
    q10 = joblib.load(PATHS.insurance_model_dir / "quantile_p10.joblib")
    q90 = joblib.load(PATHS.insurance_model_dir / "quantile_p90.joblib")
    cluster_bundle = joblib.load(PATHS.insurance_model_dir / "phenotype_clusterer.joblib")

    preds = reg.predict(X_clean)
    p10 = q10.predict(X_clean)
    p90 = q90.predict(X_clean)
    intervals = [format_prediction_interval(lo, pt, hi) for lo, pt, hi in zip(p10, preds, p90)]
    outliers = [cluster_bundle.assess_profile(X_clean.iloc[[idx]])["is_density_outlier"] for idx in range(len(X_clean))]

    df_out = df.copy()
    df_out["pred_annual_charges"] = [iv.point for iv in intervals]
    df_out["pred_p10"] = [iv.low for iv in intervals]
    df_out["pred_p90"] = [iv.high for iv in intervals]
    df_out["is_density_outlier"] = outliers

    smoker_mean = float(df_out[df_out["smoker"] == "yes"]["pred_annual_charges"].mean())
    nonsmoker_mean = float(df_out[df_out["smoker"] == "no"]["pred_annual_charges"].mean())
    df_out.to_csv(PATHS.health_real_verified_csv, index=False)
    return {
        "source": "CDC BRFSS 2020 (10 Alabama, 6 Arizona)",
        "check_type": "Qualitative behavior & monotonicity sanity check (no ground-truth charges)",
        "n_profiles": int(len(df_out)),
        "nonsmoker_mean_pred": round(nonsmoker_mean, 2),
        "smoker_mean_pred": round(smoker_mean, 2),
        "smoker_multiplier": round(smoker_mean / max(1.0, nonsmoker_mean), 2),
        "density_outliers_flagged": int(sum(outliers)),
        "monotonic_check_passed": bool(smoker_mean > nonsmoker_mean * 2.0),
    }


def verify_student_real() -> dict:
    df = pd.read_csv(DATA_DIR / "student_real_mapped.csv")
    reg = joblib.load(MODELS_DIR / "student" / "champion_regressor.joblib")
    clf = joblib.load(MODELS_DIR / "student" / "champion_classifier.joblib")
    card = json.loads((MODELS_DIR / "student" / "model_card.json").read_text(encoding="utf-8"))
    thresh = float(card["tuned_probability_threshold"])

    X = df[STUDENT_RAW_FEATURES]
    pred_scores = reg.predict(X)
    at_risk_probs = clf.predict_proba(X)[:, 1]
    at_risk_flags = (at_risk_probs >= thresh).astype(int)

    df_out = df.copy()
    df_out["pred_exam_score"] = np.round(pred_scores, 2)
    df_out["pred_at_risk_prob"] = np.round(at_risk_probs, 4)
    df_out["pred_at_risk_flag"] = at_risk_flags
    df_out.to_csv(DATA_DIR / "student_real_verified_predictions.csv", index=False)

    corr_with_uci_g3 = float(np.corrcoef(df_out["uci_G3_20pt"], df_out["pred_exam_score"])[0, 1])
    non_drop = df_out[df_out["uci_G3_20pt"] > 0]
    corr_non_drop = float(np.corrcoef(non_drop["uci_G3_20pt"], non_drop["pred_exam_score"])[0, 1])
    low_tier_mean = float(df_out[df_out["uci_G3_20pt"] <= 10]["pred_exam_score"].mean())
    high_tier_mean = float(df_out[df_out["uci_G3_20pt"] >= 14]["pred_exam_score"].mean())
    return {
        "n_students": len(df_out),
        "corr_with_real_uci_G3": round(corr_with_uci_g3, 4),
        "corr_non_dropout_uci_G3": round(corr_non_drop, 4),
        "low_performing_uci_mean_pred": round(low_tier_mean, 2),
        "high_performing_uci_mean_pred": round(high_tier_mean, 2),
        "at_risk_flagged_count": int(at_risk_flags.sum()),
        "monotonic_rank_passed": bool(high_tier_mean > low_tier_mean and corr_non_drop > 0.5),
    }


def verify_phishing_real() -> dict:
    df = pd.read_csv(DATA_DIR / "phishing_real_live_urls.csv")
    dom_clf = joblib.load(MODELS_DIR / "phishing" / "champion_dom_classifier.joblib")
    url_clf = joblib.load(MODELS_DIR / "phishing" / "url_fallback_classifier.joblib")
    iso_clf = joblib.load(MODELS_DIR / "phishing" / "zeroday_isolation_forest.joblib")

    probs_legit = []
    modes = []
    anomaly_flags = []
    for _, row in df.iterrows():
        waf_flag = bool(row.get("waf_phishing_flag", False))
        reachable = bool(row.get("reachable", False))
        bot_blocked = bool(row.get("bot_blocked", False))
        if waf_flag:
            probs_legit.append(0.01)
            modes.append("WAF_PHISH_INTERSTITIAL")
            anomaly_flags.append(1)
            continue

        x_url = pd.DataFrame([{c: float(row.get(c, 0.0) or 0.0) for c in URL_DEALIASED_FEATURES}])
        p_url = float(url_clf.predict_proba(x_url)[:, 1][0])

        if reachable and not bot_blocked:
            x_dom = pd.DataFrame([{c: float(row.get(c, 0.0) or 0.0) for c in PROD_URL_DOM_FEATURES}])
            p_dom = float(dom_clf.predict_proba(x_dom)[:, 1][0])
            iso_anom = int(iso_clf.decision_function(x_dom)[0] < 0)
            # Blend slightly with URL fallback when DOM is sparse/JS-minimal
            p_final = 0.85 * p_dom + 0.15 * p_url if float(row.get("LineOfCode", 0)) < 50 else p_dom
            probs_legit.append(p_final)
            modes.append("LIVE_URL_PLUS_DOM")
            anomaly_flags.append(iso_anom)
        else:
            probs_legit.append(p_url)
            modes.append("URL_ONLY_FALLBACK")
            anomaly_flags.append(0)

    df_out = df.copy()
    df_out["pred_legit_prob"] = np.round(probs_legit, 4)
    df_out["pred_phishing_prob"] = np.round(1.0 - np.asarray(probs_legit), 4)
    df_out["pred_label"] = (np.asarray(probs_legit) >= 0.5).astype(int)
    df_out["inference_mode"] = modes
    df_out["zeroday_anomaly_flag"] = anomaly_flags
    df_out.to_csv(DATA_DIR / "phishing_real_verified_predictions.csv", index=False)

    y_true = df_out["true_label"].astype(int).values
    y_pred = df_out["pred_label"].astype(int).values
    acc = float(accuracy_score(y_true, y_pred))
    phish_rec = float(recall_score(1 - y_true, 1 - y_pred, zero_division=0))
    legit_rec = float(recall_score(y_true, y_pred, zero_division=0))
    phish_f1 = float(f1_score(1 - y_true, 1 - y_pred, zero_division=0))
    return {
        "n_urls": len(df_out),
        "overall_accuracy": round(acc, 4),
        "phishing_recall": round(phish_rec, 4),
        "legitimate_recall": round(legit_rec, 4),
        "phishing_f1": round(phish_f1, 4),
        "misclassified_urls": df_out[df_out["true_label"] != df_out["pred_label"]][
            ["url", "true_label", "pred_label", "pred_phishing_prob", "inference_mode", "http_status"]
        ].to_dict(orient="records"),
    }


def main() -> None:
    summary = {
        "health": verify_health_real(),
        "student": verify_student_real(),
        "phishing": verify_phishing_real(),
    }
    (DATA_DIR / "verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
