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
    "Simulation deltas reflect observational statistical associations across historical cohort patterns, "
    "not causal medical outcome guarantees or commercial insurance underwriting rates (van Geloven et al., 2020)."
)


class InsuranceFeatureEngineer(BaseEstimator, TransformerMixin):
    """Fit-free WHO-grounded feature transformer without silent boundary clipping."""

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
        is_obese = (out["bmi"] >= WHO_OBESE_BMI).astype(float)
        is_overweight = ((out["bmi"] >= WHO_OVERWEIGHT_BMI) & (out["bmi"] < WHO_OBESE_BMI)).astype(float)
        bmi_excess = np.maximum(0.0, out["bmi"] - WHO_OVERWEIGHT_BMI)

        out["is_smoker"] = is_smoker
        out["is_obese"] = is_obese
        out["is_overweight"] = is_overweight
        out["bmi_excess_25"] = bmi_excess
        out["age_sq"] = out["age"] ** 2
        out["smoker_x_bmi"] = is_smoker * out["bmi"]
        out["smoker_x_obese"] = is_smoker * is_obese
        out["smoker_x_age"] = is_smoker * out["age"]
        out["family_size"] = 1.0 + out["children"]
        out["has_children"] = (out["children"] > 0).astype(float)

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
    """Simulate preventive health-economics profile comparisons without claiming causality."""
    clean_prof = dict(profile)
    base_df = pd.DataFrame([clean_prof])[list(INSURANCE_RAW_COLUMNS)]
    base_cost = max(0.0, float(predict_point_fn(base_df)[0]))
    scenarios: list[dict[str, Any]] = []

    if str(clean_prof["smoker"]).strip().lower() == "yes":
        quit_prof = dict(clean_prof, smoker="no")
        c_quit = max(0.0, float(predict_point_fn(pd.DataFrame([quit_prof])[list(INSURANCE_RAW_COLUMNS)])[0]))
        savings = max(0.0, base_cost - c_quit)
        scenarios.append({
            "id": "smoking_cessation",
            "title": "Tobacco Cessation Scenario",
            "change": "smoker: yes -> no",
            "projected_cost": round(c_quit, 2),
            "annual_savings": round(savings, 2),
            "reduction_pct": round((savings / max(1.0, base_cost)) * 100.0, 1),
            "associative_note": NON_CAUSAL_DISCLAIMER,
        })

    if float(clean_prof["bmi"]) >= WHO_OVERWEIGHT_BMI:
        target_bmi = 24.5 if float(clean_prof["bmi"]) >= 26.0 else 23.0
        bmi_prof = dict(clean_prof, bmi=target_bmi)
        c_bmi = max(0.0, float(predict_point_fn(pd.DataFrame([bmi_prof])[list(INSURANCE_RAW_COLUMNS)])[0]))
        savings = max(0.0, base_cost - c_bmi)
        scenarios.append({
            "id": "bmi_normalization",
            "title": "WHO Normal-BMI Benchmark",
            "change": f"bmi: {float(clean_prof['bmi']):.1f} -> {target_bmi:.1f}",
            "projected_cost": round(c_bmi, 2),
            "annual_savings": round(savings, 2),
            "reduction_pct": round((savings / max(1.0, base_cost)) * 100.0, 1),
            "associative_note": NON_CAUSAL_DISCLAIMER,
        })

    if str(clean_prof["smoker"]).strip().lower() == "yes" and float(clean_prof["bmi"]) >= WHO_OVERWEIGHT_BMI:
        both_prof = dict(clean_prof, smoker="no", bmi=24.5)
        c_both = max(0.0, float(predict_point_fn(pd.DataFrame([both_prof])[list(INSURANCE_RAW_COLUMNS)])[0]))
        savings = max(0.0, base_cost - c_both)
        scenarios.append({
            "id": "combined_ncd_prevention",
            "title": "Combined SDG 3.4 Preventive Profile",
            "change": "smoker: no & bmi: 24.5",
            "projected_cost": round(c_both, 2),
            "annual_savings": round(savings, 2),
            "reduction_pct": round((savings / max(1.0, base_cost)) * 100.0, 1),
            "associative_note": NON_CAUSAL_DISCLAIMER,
        })

    if not scenarios:
        stress_prof = dict(clean_prof, smoker="yes", bmi=max(33.0, float(clean_prof["bmi"])))
        c_stress = max(0.0, float(predict_point_fn(pd.DataFrame([stress_prof])[list(INSURANCE_RAW_COLUMNS)])[0]))
        shield = max(0.0, c_stress - base_cost)
        scenarios.append({
            "id": "preventive_protection_buffer",
            "title": "Current Preventive Risk Shield",
            "change": "Baseline protected vs smoker + BMI >= 33 profile",
            "projected_cost": round(base_cost, 2),
            "annual_savings": round(shield, 2),
            "reduction_pct": round((shield / max(1.0, c_stress)) * 100.0, 1),
            "associative_note": NON_CAUSAL_DISCLAIMER,
        })

    return scenarios
