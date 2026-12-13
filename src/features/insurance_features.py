from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


INSURANCE_RAW_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]


class InsuranceFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-grounded non-linear health risk feature transformer (fit-free, zero leakage)."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[INSURANCE_RAW_COLUMNS].copy()
        df["age"] = pd.to_numeric(df["age"], errors="coerce").clip(18, 100)
        df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce").clip(12.0, 65.0)
        df["children"] = pd.to_numeric(df["children"], errors="coerce").clip(0, 15)
        df["sex"] = df["sex"].astype(str).str.lower().str.strip()
        df["smoker"] = df["smoker"].astype(str).str.lower().str.strip()
        df["region"] = df["region"].astype(str).str.lower().str.strip()

        is_smoker = (df["smoker"] == "yes").astype(float)
        is_obese = (df["bmi"] >= 30.0).astype(float)
        is_overweight = ((df["bmi"] >= 25.0) & (df["bmi"] < 30.0)).astype(float)
        bmi_excess = np.maximum(0.0, df["bmi"] - 25.0)

        df["is_smoker"] = is_smoker
        df["is_obese"] = is_obese
        df["is_overweight"] = is_overweight
        df["bmi_excess_25"] = bmi_excess
        df["age_sq"] = df["age"] ** 2
        df["smoker_x_bmi"] = is_smoker * df["bmi"]
        df["smoker_x_obese"] = is_smoker * is_obese
        df["smoker_x_age"] = is_smoker * df["age"]
        df["family_size"] = 1.0 + df["children"]
        df["has_children"] = (df["children"] > 0).astype(float)
        return df


def bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25.0:
        return "Normal"
    if bmi < 30.0:
        return "Overweight"
    return "Obese (Class I+)"


def compute_insurance_counterfactuals(
    profile: dict,
    predict_point_fn,
) -> list[dict]:
    """Simulate SDG-3 preventive health interventions and annual savings."""
    base_df = pd.DataFrame([profile])
    base_cost = float(predict_point_fn(base_df)[0])
    scenarios = []

    if str(profile["smoker"]).lower() == "yes":
        quit_prof = dict(profile, smoker="no")
        c_quit = float(predict_point_fn(pd.DataFrame([quit_prof]))[0])
        scenarios.append({
            "id": "smoking_cessation",
            "title": "Tobacco Cessation Program",
            "change": "smoker: yes -> no",
            "projected_cost": round(c_quit, 2),
            "annual_savings": round(max(0.0, base_cost - c_quit), 2),
            "reduction_pct": round(max(0.0, (base_cost - c_quit) / max(1.0, base_cost) * 100.0), 1),
        })

    if float(profile["bmi"]) >= 25.0:
        target_bmi = 24.5 if float(profile["bmi"]) >= 26.0 else 23.0
        bmi_prof = dict(profile, bmi=target_bmi)
        c_bmi = float(predict_point_fn(pd.DataFrame([bmi_prof]))[0])
        scenarios.append({
            "id": "bmi_normalization",
            "title": "Metabolic & Weight Optimization",
            "change": f"bmi: {float(profile['bmi']):.1f} -> {target_bmi:.1f}",
            "projected_cost": round(c_bmi, 2),
            "annual_savings": round(max(0.0, base_cost - c_bmi), 2),
            "reduction_pct": round(max(0.0, (base_cost - c_bmi) / max(1.0, base_cost) * 100.0), 1),
        })

    if str(profile["smoker"]).lower() == "yes" and float(profile["bmi"]) >= 25.0:
        both_prof = dict(profile, smoker="no", bmi=24.5)
        c_both = float(predict_point_fn(pd.DataFrame([both_prof]))[0])
        scenarios.append({
            "id": "combined_ncd_prevention",
            "title": "Combined SDG 3.4 NCD Prevention",
            "change": f"smoker: no & bmi: 24.5",
            "projected_cost": round(c_both, 2),
            "annual_savings": round(max(0.0, base_cost - c_both), 2),
            "reduction_pct": round(max(0.0, (base_cost - c_both) / max(1.0, base_cost) * 100.0), 1),
        })

    if not scenarios:
        # Healthy baseline comparison: show cost protection vs smoking+obese risk
        stress_prof = dict(profile, smoker="yes", bmi=max(33.0, float(profile["bmi"])))
        c_stress = float(predict_point_fn(pd.DataFrame([stress_prof]))[0])
        scenarios.append({
            "id": "preventive_protection_buffer",
            "title": "Current Preventive Risk Shield",
            "change": "Protected vs smoker + BMI >= 33 cohort",
            "projected_cost": round(base_cost, 2),
            "annual_savings": round(max(0.0, c_stress - base_cost), 2),
            "reduction_pct": round(max(0.0, (c_stress - base_cost) / max(1.0, c_stress) * 100.0), 1),
        })

    return scenarios
