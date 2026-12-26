from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import INSURANCE_RAW_COLUMNS, PATHS, WHO_OBESE_BMI
from src.features.insurance_features import (
    NON_CAUSAL_DISCLAIMER,
    bmi_category,
    compare_two_profiles,
    compute_insurance_counterfactuals,
)
from src.validation.insurance_validator import validate_inference_dataframe

logger = logging.getLogger(__name__)


class ModelNotReadyError(RuntimeError):
    """Raised when model artifacts are missing, corrupt, or blocked by safety gates."""


class HealthCostService:
    """Thread-safe model loader and inference engine gated by automated safety verification."""

    def __init__(self, model_dir: Path | None = None):
        self.model_dir = model_dir or PATHS.insurance_model_dir
        self._loaded = False
        self.reg: Any = None
        self.baseline_reg: Any = None
        self.card: dict[str, Any] = {}

    def reload(self) -> None:
        self._loaded = False
        self.ensure_loaded()

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        card_path = self.model_dir / "model_card.json"
        required_files = [
            card_path,
            self.model_dir / "champion_regressor.joblib",
            self.model_dir / "baseline_regressor.joblib",
        ]
        missing = [p.name for p in required_files if not p.exists()]
        if missing:
            raise ModelNotReadyError(f"Missing model artifact(s): {missing}")

        try:
            card = json.loads(card_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ModelNotReadyError(f"Corrupt model_card.json: {exc}") from exc

        gates = card.get("safety_gates", [])
        gates_ok = bool(gates) and all(bool(g.get("passed")) for g in gates)
        prod_ready = bool(card.get("production_ready", gates_ok))
        if not (gates_ok and prod_ready):
            failed = [g.get("name", "unknown") for g in gates if not g.get("passed")]
            raise ModelNotReadyError(f"Model blocked by safety gates: {failed}")

        try:
            self.reg = joblib.load(self.model_dir / "champion_regressor.joblib")
            self.baseline_reg = joblib.load(self.model_dir / "baseline_regressor.joblib")
            self.card = card
            self._loaded = True
            logger.info("Loaded HealthCost Guard champion '%s' successfully.", card.get("champion_model"))
        except Exception as exc:
            raise ModelNotReadyError(f"Failed loading model artifacts: {exc}") from exc

    def predict_profile(self, profile: dict[str, Any]) -> dict[str, Any]:
        self.ensure_loaded()
        df_raw = pd.DataFrame([profile])[list(INSURANCE_RAW_COLUMNS)]
        df_clean, _ = validate_inference_dataframe(df_raw, allow_extra_columns=False)

        pred_annual = round(max(0.0, float(self.reg.predict(df_clean)[0])), 2)
        baseline_annual = round(max(0.0, float(self.baseline_reg.predict(df_clean)[0])), 2)

        clean_prof = df_clean.iloc[0].to_dict()
        counterfactuals = compute_insurance_counterfactuals(clean_prof, self.reg.predict)

        is_smoker = clean_prof["smoker"] == "yes"
        is_obese = float(clean_prof["bmi"]) >= WHO_OBESE_BMI
        if is_smoker and is_obese:
            risk_tier = "CRITICAL"
        elif is_smoker or is_obese or int(clean_prof["age"]) >= 50:
            risk_tier = "ELEVATED"
        else:
            risk_tier = "LOW"

        return {
            "model": self.card["champion_model"],
            "predicted_annual_cost": pred_annual,
            "monthly_equivalent": round(pred_annual / 12.0, 2),
            "baseline_model": self.card["raw_baseline_metrics"]["model"],
            "baseline_annual_cost": baseline_annual,
            "baseline_delta": round(pred_annual - baseline_annual, 2),
            "bmi_category": bmi_category(float(clean_prof["bmi"])),
            "risk_tier": risk_tier,
            "feature_weights": self.card["feature_weights"],
            "counterfactuals": counterfactuals,
            "disclaimer": NON_CAUSAL_DISCLAIMER,
            "input_echo": clean_prof,
        }

    def compare_profiles(self, profile_a: dict[str, Any], profile_b: dict[str, Any]) -> dict[str, Any]:
        self.ensure_loaded()
        df_a, _ = validate_inference_dataframe(pd.DataFrame([profile_a])[list(INSURANCE_RAW_COLUMNS)], allow_extra_columns=False)
        df_b, _ = validate_inference_dataframe(pd.DataFrame([profile_b])[list(INSURANCE_RAW_COLUMNS)], allow_extra_columns=False)
        clean_a = df_a.iloc[0].to_dict()
        clean_b = df_b.iloc[0].to_dict()
        result = compare_two_profiles(clean_a, clean_b, self.reg.predict)
        result["model"] = self.card["champion_model"]
        return result
