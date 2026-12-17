from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Root and filesystem paths

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ProjectPaths:
    repo_root: Path = REPO_ROOT
    raw_insurance_csv: Path = REPO_ROOT / "data" / "raw" / "insurance" / "insurance.csv"
    real_verification_dir: Path = REPO_ROOT / "data" / "real_verification"
    health_real_profiles_csv: Path = REPO_ROOT / "data" / "real_verification" / "health_real_profiles.csv"
    health_real_verified_csv: Path = REPO_ROOT / "data" / "real_verification" / "health_real_verified_predictions.csv"
    verification_summary_json: Path = REPO_ROOT / "data" / "real_verification" / "verification_summary.json"
    models_root: Path = REPO_ROOT / "models"
    insurance_model_dir: Path = REPO_ROOT / "models" / "insurance"
    mlops_dir: Path = REPO_ROOT / "mlops"
    mlflow_db: Path = REPO_ROOT / "mlops" / "mlflow.db"
    mlflow_artifacts_dir: Path = REPO_ROOT / "mlops" / "mlruns"
    web_dir: Path = REPO_ROOT / "src" / "web"


PATHS = ProjectPaths()

# Domain bounds and clinical thresholds (WHO 2024 & Proposal ML v1)

INSURANCE_RAW_COLUMNS: list[str] = ["age", "sex", "bmi", "children", "smoker", "region"]
INSURANCE_TARGET_COLUMN: str = "charges"
INSURANCE_TRAINING_COLUMNS: list[str] = [*INSURANCE_RAW_COLUMNS, INSURANCE_TARGET_COLUMN]

AGE_MIN: int = 18
AGE_MAX: int = 100
BMI_MIN: float = 12.0
BMI_MAX: float = 65.0
CHILDREN_MIN: int = 0
CHILDREN_MAX: int = 12
CHARGES_MIN_EXCLUSIVE: float = 0.0
MIN_TRAINING_ROWS: int = 40

WHO_UNDERWEIGHT_BMI: float = 18.5
WHO_OVERWEIGHT_BMI: float = 25.0
WHO_OBESE_BMI: float = 30.0

ALLOWED_SEX: tuple[str, ...] = ("female", "male")
ALLOWED_SMOKER: tuple[str, ...] = ("no", "yes")
ALLOWED_REGION: tuple[str, ...] = ("northeast", "northwest", "southeast", "southwest")

# Modeling, clustering, and safety-gate hyperparameters

RANDOM_STATE: int = 42
TEST_SIZE: float = 0.20
CV_FOLDS: int = 5
CHARGE_QUARTILE_BINS: int = 4

RIDGE_ALPHA: float = 10.0
SVR_C: float = 15.0
SVR_EPSILON: float = 0.08
QUANTILE_LOW: float = 0.10
QUANTILE_HIGH: float = 0.90

KMEANS_CLUSTERS: int = 4
KMEANS_N_INIT: int = 20
KMEANS_SWEEP_RANGE: tuple[int, ...] = (2, 3, 4, 5, 6)
DBSCAN_EPS: float = 0.95
DBSCAN_MIN_SAMPLES: int = 12
DBSCAN_SWEEP_EPS: tuple[float, ...] = (0.75, 0.95, 1.15)
DBSCAN_SWEEP_MIN_SAMPLES: tuple[int, ...] = (8, 12, 16)

SAFETY_MAX_R2_GAP: float = 0.06
SAFETY_MIN_TEST_R2: float = 0.84
SAFETY_MIN_MONOTONIC_DELTA: float = 15000.0
CALIBRATION_MIN_COVERAGE: float = 0.75
CALIBRATION_MAX_COVERAGE: float = 0.85
EXTREME_OUTLIER_COST_FLOOR: float = 400.0

# Runtime service and MLflow defaults

MLFLOW_EXPERIMENT_NAME: str = "sdg3_health_insurance_cost"
MLFLOW_CHAMPION_MODEL_NAME: str = "HealthCostGuardChampion"
MAX_JSON_BODY_BYTES: int = 65536


def get_env_str(key: str, default: str) -> str:
    value = os.getenv(key)
    if value is None or not value.strip():
        return default
    return value.strip()


def get_mlflow_tracking_uri() -> str:
    return get_env_str("MLFLOW_TRACKING_URI", f"sqlite:///{PATHS.mlflow_db.as_posix()}")


def get_log_level() -> str:
    return get_env_str("HEALTHCOST_LOG_LEVEL", "INFO").upper()


def get_cors_origins() -> list[str]:
    raw = get_env_str(
        "HEALTHCOST_CORS_ORIGINS",
        "http://127.0.0.1:8000,http://localhost:8000,http://127.0.0.1:5173,http://localhost:5173",
    )
    return [origin.strip() for origin in raw.split(",") if origin.strip()]
