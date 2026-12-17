from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (
    INSURANCE_RAW_COLUMNS,
    WHO_OBESE_BMI,
    WHO_OVERWEIGHT_BMI,
    WHO_UNDERWEIGHT_BMI,
)
from src.validation.insurance_validator import validate_inference_dataframe

NON_CAUSAL_DISCLAIMER = (
    "Simulation differences show observational statistical associations across historical U.S. profiles, "
    "not causal intervention savings, clinical diagnosis, or commercial insurance rates (van Geloven et al., 2020)."
)


class InsuranceFeatureEngineer(BaseEstimator, TransformerMixin):
    """Fit-free polynomial and interaction transformer (age^2, bmi^2, bmi * smoker)."""

    def fit(self, X: pd.DataFrame, y: Any = None) -> InsuranceFeatureEngineer:
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Feature transformer requires a pandas DataFrame.")
        raw_cols = list(INSURANCE_RAW_COLUMNS)
        missing = [c for c in raw_cols if c not in X.columns]
        if missing:
            validate_inference_dataframe(X, allow_extra_columns=False)
        clean_df, _ = validate_inference_dataframe(X[raw_cols], allow_extra_columns=False)
        out = clean_df.copy()

        out["age"] = out["age"].astype(float)
        out["bmi"] = out["bmi"].astype(float)
        out["children"] = out["children"].astype(float)

        is_smoker = (out["smoker"] == "yes").astype(float)
        out["is_smoker"] = is_smoker
        out["age_sq"] = out["age"] ** 2
        out["bmi_sq"] = out["bmi"] ** 2
        out["smoker_x_bmi"] = is_smoker * out["bmi"]

        numeric_check = out.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        if not np.all(np.isfinite(numeric_check)):
            raise ValueError("Non-finite value produced during feature transformation.")
        return out


def bmi_category(bmi: float) -> str:
    """Map numeric BMI to standard WHO adult classification labels."""
    if bmi < WHO_UNDERWEIGHT_BMI:
        return "Underweight"
    if bmi < WHO_OVERWEIGHT_BMI:
        return "Normal"
    if bmi < WHO_OBESE_BMI:
        return "Overweight"
    return "Obese (Class I+)"


def compute_insurance_counterfactuals(
    profile: dict[str, Any],
    predict_point_fn: Callable[[pd.DataFrame], np.ndarray],
) -> list[dict[str, Any]]:
    """Simulate single-attribute hypothetical profile shifts holding other predictors constant."""
    clean_prof = dict(profile)
    cols = list(INSURANCE_RAW_COLUMNS)
    base_cost = max(0.0, float(predict_point_fn(pd.DataFrame([clean_prof])[cols])[0]))
    scenarios: list[dict[str, Any]] = []

    if str(clean_prof["smoker"]).strip().lower() == "yes":
        quit_prof = dict(clean_prof, smoker="no")
        c_quit = max(0.0, float(predict_point_fn(pd.DataFrame([quit_prof])[cols])[0]))
        savings = max(0.0, base_cost - c_quit)
        scenarios.append({
            "id": "smoking_status_shift",
            "title": "Hypothetical Non-Smoker Profile",
            "change": "smoker: yes -> no",
            "projected_cost": round(c_quit, 2),
            "annual_savings": round(savings, 2),
            "reduction_pct": round((savings / max(1.0, base_cost)) * 100.0, 1),
            "associative_note": NON_CAUSAL_DISCLAIMER,
        })

    if float(clean_prof["bmi"]) >= WHO_OVERWEIGHT_BMI:
        target_bmi = 24.5 if float(clean_prof["bmi"]) >= 26.0 else 23.0
        bmi_prof = dict(clean_prof, bmi=target_bmi)
        c_bmi = max(0.0, float(predict_point_fn(pd.DataFrame([bmi_prof])[cols])[0]))
        savings = max(0.0, base_cost - c_bmi)
        scenarios.append({
            "id": "bmi_normalization",
            "title": "Hypothetical Normal-BMI Benchmark",
            "change": f"bmi: {float(clean_prof['bmi']):.1f} -> {target_bmi:.1f}",
            "projected_cost": round(c_bmi, 2),
            "annual_savings": round(savings, 2),
            "reduction_pct": round((savings / max(1.0, base_cost)) * 100.0, 1),
            "associative_note": NON_CAUSAL_DISCLAIMER,
        })

    if str(clean_prof["smoker"]).strip().lower() == "yes" and float(clean_prof["bmi"]) >= WHO_OVERWEIGHT_BMI:
        both_prof = dict(clean_prof, smoker="no", bmi=24.5)
        c_both = max(0.0, float(predict_point_fn(pd.DataFrame([both_prof])[cols])[0]))
        savings = max(0.0, base_cost - c_both)
        scenarios.append({
            "id": "combined_profile_shift",
            "title": "Combined Non-Smoker + Normal BMI",
            "change": f"smoker=no & bmi {float(clean_prof['bmi']):.1f} -> 24.5",
            "projected_cost": round(c_both, 2),
            "annual_savings": round(savings, 2),
            "reduction_pct": round((savings / max(1.0, base_cost)) * 100.0, 1),
            "associative_note": NON_CAUSAL_DISCLAIMER,
        })

    if not scenarios:
        high_risk = dict(clean_prof, smoker="yes", bmi=max(32.0, float(clean_prof["bmi"])))
        c_high = max(0.0, float(predict_point_fn(pd.DataFrame([high_risk])[cols])[0]))
        delta = max(0.0, c_high - base_cost)
        scenarios.append({
            "id": "preventive_protection_buffer",
            "title": "High-Risk Contrast Reference",
            "change": f"Contrast vs smoker with BMI {high_risk['bmi']:.1f}",
            "projected_cost": round(c_high, 2),
            "annual_savings": round(delta, 2),
            "reduction_pct": round((delta / max(1.0, c_high)) * 100.0, 1),
            "associative_note": NON_CAUSAL_DISCLAIMER,
        })

    return scenarios


def compare_two_profiles(
    profile_a: dict[str, Any],
    profile_b: dict[str, Any],
    predict_point_fn: Callable[[pd.DataFrame], np.ndarray],
) -> dict[str, Any]:
    """Compare two clean hypothetical profiles directly and return deterministic USD delta."""
    cols = list(INSURANCE_RAW_COLUMNS)
    df_pair = pd.DataFrame([profile_a, profile_b])[cols]
    preds = np.maximum(0.0, np.asarray(predict_point_fn(df_pair), dtype=float))
    cost_a = round(float(preds[0]), 2)
    cost_b = round(float(preds[1]), 2)
    delta = round(cost_b - cost_a, 2)
    pct = round((delta / max(1.0, cost_a)) * 100.0, 1)
    return {
        "profile_a": profile_a,
        "profile_b": profile_b,
        "cost_a": cost_a,
        "cost_b": cost_b,
        "delta_b_minus_a": delta,
        "pct_change": pct,
        "disclaimer": NON_CAUSAL_DISCLAIMER,
    }
