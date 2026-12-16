from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    davies_bouldin_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from src.common.logging_config import configure_logging
from src.common.mlflow_utils import log_experiment_run
from src.common.safety import (
    check_generalization_gap,
    check_monotonic_pair,
    check_no_nan_inf,
    check_quantile_calibration,
    regression_subgroup_audit,
)
from src.config import (
    ALLOWED_REGION,
    ALLOWED_SEX,
    ALLOWED_SMOKER,
    CALIBRATION_MAX_COVERAGE,
    CALIBRATION_MIN_COVERAGE,
    CHARGE_QUARTILE_BINS,
    CV_FOLDS,
    DBSCAN_EPS,
    DBSCAN_MIN_SAMPLES,
    INSURANCE_RAW_COLUMNS,
    INSURANCE_TARGET_COLUMN,
    KMEANS_CLUSTERS,
    KMEANS_N_INIT,
    MLFLOW_CHAMPION_MODEL_NAME,
    MLFLOW_EXPERIMENT_NAME,
    PATHS,
    QUANTILE_HIGH,
    QUANTILE_LOW,
    RANDOM_STATE,
    RIDGE_ALPHA,
    SAFETY_MAX_R2_GAP,
    SAFETY_MIN_MONOTONIC_DELTA,
    SAFETY_MIN_TEST_R2,
    SVR_C,
    SVR_EPSILON,
    TEST_SIZE,
)
from src.features.insurance_features import InsuranceFeatureEngineer
from src.models.cluster_ood import DensityOODClusterBundle
from src.models.quantile_guard import format_prediction_interval
from src.validation.insurance_validator import validate_training_dataframe

configure_logging()
logger = logging.getLogger(__name__)


# Preprocessing builder isolated per candidate pipeline

def _build_preprocessor(use_poly: bool = False) -> ColumnTransformer:
    cat_cols = ["sex", "smoker", "region"]
    num_cols = [
        "age", "bmi", "children", "is_smoker", "is_obese", "is_overweight",
        "bmi_excess_25", "age_sq", "smoker_x_bmi", "smoker_x_obese",
        "smoker_x_age", "family_size", "has_children",
    ]
    num_steps: list[tuple[str, Any]] = [("scaler", StandardScaler())]
    if use_poly:
        num_steps.append(("poly", PolynomialFeatures(degree=2, include_bias=False)))
    ohe = OneHotEncoder(
        categories=[list(ALLOWED_SEX), list(ALLOWED_SMOKER), list(ALLOWED_REGION)],
        handle_unknown="error",
        sparse_output=False,
    )
    ct = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", ohe, cat_cols),
        ],
        remainder="drop",
    )
    ct.set_output(transform="pandas")
    return ct


def _row_hashes(df: pd.DataFrame) -> set[str]:
    return {
        hashlib.sha256(",".join(str(v) for v in row).encode("utf-8")).hexdigest()
        for row in df.to_numpy()
    }


def _build_candidates() -> dict[str, tuple[Pipeline, dict[str, Any]]]:
    return {
        "OLS_LinearRegression": (
            Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_preprocessor(use_poly=False)),
                ("reg", LinearRegression()),
            ]),
            {"family": "linear", "poly": False},
        ),
        "Poly2_Ridge": (
            Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_preprocessor(use_poly=True)),
                ("reg", Ridge(alpha=RIDGE_ALPHA, random_state=RANDOM_STATE)),
            ]),
            {"family": "polynomial_ridge", "alpha": RIDGE_ALPHA, "degree": 2},
        ),
        "SVR_RBF_LogTarget": (
            Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_preprocessor(use_poly=False)),
                ("reg", TransformedTargetRegressor(
                    regressor=SVR(kernel="rbf", C=SVR_C, epsilon=SVR_EPSILON),
                    func=np.log1p,
                    inverse_func=np.expm1,
                )),
            ]),
            {"family": "svm", "kernel": "rbf", "C": SVR_C, "epsilon": SVR_EPSILON, "log_target": True},
        ),
        "RandomForest": (
            Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_preprocessor(use_poly=False)),
                ("reg", RandomForestRegressor(
                    n_estimators=300, max_depth=7, min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1
                )),
            ]),
            {"family": "random_forest", "n_estimators": 300, "max_depth": 7, "min_samples_leaf": 4},
        ),
        "XGBoost": (
            Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_preprocessor(use_poly=False)),
                ("reg", XGBRegressor(
                    n_estimators=260, max_depth=3, learning_rate=0.04,
                    subsample=0.85, colsample_bytree=0.85, reg_lambda=2.0,
                    random_state=RANDOM_STATE, n_jobs=-1,
                )),
            ]),
            {"family": "xgboost", "n_estimators": 260, "max_depth": 3, "lr": 0.04, "reg_lambda": 2.0},
        ),
        "LightGBM": (
            Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_preprocessor(use_poly=False)),
                ("reg", LGBMRegressor(
                    n_estimators=240, max_depth=4, num_leaves=12, learning_rate=0.04,
                    min_child_samples=18, subsample=0.85, colsample_bytree=0.85,
                    random_state=RANDOM_STATE, verbose=-1,
                )),
            ]),
            {"family": "lightgbm", "n_estimators": 240, "max_depth": 4, "num_leaves": 12},
        ),
        "CatBoost": (
            Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_preprocessor(use_poly=False)),
                ("reg", CatBoostRegressor(
                    iterations=350, depth=4, learning_rate=0.04,
                    l2_leaf_reg=5.0, random_seed=RANDOM_STATE, verbose=0,
                )),
            ]),
            {"family": "catboost", "iterations": 350, "depth": 4, "lr": 0.04, "l2_leaf_reg": 5.0},
        ),
        "MLP_NeuralNet": (
            Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_preprocessor(use_poly=False)),
                ("reg", MLPRegressor(
                    hidden_layer_sizes=(64, 32), activation="relu", alpha=1.0,
                    max_iter=1200, early_stopping=True, random_state=RANDOM_STATE,
                )),
            ]),
            {"family": "ann", "hidden": "(64,32)", "alpha": 1.0, "early_stopping": True},
        ),
    }


def _fit_clusters_and_outliers(X_train: pd.DataFrame) -> tuple[DensityOODClusterBundle, float, float, int]:
    cluster_cols = ["age", "bmi", "children", "is_smoker", "smoker_x_bmi"]
    eng_train = InsuranceFeatureEngineer().fit_transform(X_train)[cluster_cols]
    cluster_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=KMEANS_CLUSTERS, n_init=KMEANS_N_INIT, random_state=RANDOM_STATE)),
    ])
    cluster_pipe.fit(eng_train)
    labels_train = cluster_pipe.predict(eng_train)
    scaled_train = cluster_pipe.named_steps["scaler"].transform(eng_train)
    sil_score = float(silhouette_score(scaled_train, labels_train))
    dbi_score = float(davies_bouldin_score(scaled_train, labels_train))

    dbscan = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES)
    db_labels = dbscan.fit_predict(scaled_train)
    db_outliers = int(np.sum(db_labels == -1))

    prof_df = X_train.copy().reset_index(drop=True)
    prof_df["cluster"] = labels_train
    cluster_names: dict[int, str] = {}
    used_names: set[str] = set()
    for cid, grp in prof_df.groupby("cluster"):
        sr = float((grp["smoker"] == "yes").mean())
        mean_bmi = float(grp["bmi"].mean())
        mean_age = float(grp["age"].mean())
        mean_ch = float(grp["children"].mean())
        if sr > 0.5 and mean_bmi >= 29.5:
            cname = "Critical NCD Synergy (Smoker + Elevated BMI)"
        elif sr > 0.5:
            cname = "Tobacco Risk Cohort (Smoker, Moderate BMI)"
        elif mean_age >= 44.0:
            cname = "Mature Preventive Cohort (Non-Smoker)"
        elif mean_ch >= 1.4:
            cname = "Family Baseline Cohort (Non-Smoker w/ Dependents)"
        else:
            cname = "Young Low-Risk Cohort (Non-Smoker)"
        if cname in used_names:
            cname = f"{cname} #{int(cid)}"
        used_names.add(cname)
        cluster_names[int(cid)] = cname

    bundle = DensityOODClusterBundle(
        cluster_pipe=cluster_pipe,
        scaled_reference=scaled_train,
        cluster_cols=cluster_cols,
        cluster_names=cluster_names,
        eps=DBSCAN_EPS,
    )
    return bundle, sil_score, dbi_score, db_outliers


def run_insurance_pipeline(
    data_path: Path | None = None,
    model_dir: Path | None = None,
    log_mlflow: bool = True,
    tracking_uri_override: str | None = None,
) -> dict[str, Any]:
    """Execute end-to-end validation, 8-model tournament, clustering, safety gates, and MLOps logging."""
    src_path = data_path or PATHS.raw_insurance_csv
    out_dir = model_dir or PATHS.insurance_model_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Data Validation gate executed strictly prior to splitting
    logger.info("Loading raw dataset from %s", src_path)
    raw_df = pd.read_csv(src_path)
    df, val_report = validate_training_dataframe(raw_df, allow_extra_columns=False)
    val_report_path = out_dir / "validation_report.json"
    val_report_path.write_text(json.dumps(val_report.to_dict(), indent=2, allow_nan=False), encoding="utf-8")
    logger.info(
        "Validation passed: %d -> %d unique rows (sha256=%s)",
        val_report.raw_rows, val_report.valid_rows, val_report.data_sha256[:12],
    )

    X = df[list(INSURANCE_RAW_COLUMNS)]
    y = df[INSURANCE_TARGET_COLUMN].astype(float)

    # Stratified split on smoker status x cost quartiles with leakage disjoint check
    strat_bins = df["smoker"].astype(str) + "_" + pd.qcut(y, q=CHARGE_QUARTILE_BINS, labels=False).astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat_bins
    )
    train_records = pd.concat([X_train, y_train], axis=1)
    test_records = pd.concat([X_test, y_test], axis=1)
    overlap = _row_hashes(train_records).intersection(_row_hashes(test_records))
    if overlap or not set(X_train.index).isdisjoint(X_test.index):
        raise RuntimeError(f"Zero-leakage invariant violated: {len(overlap)} overlapping records across train/test.")

    # Fair 5-fold cross-validation tournament across 8 models
    candidates = _build_candidates()
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    leaderboard: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    run_ids: dict[str, str] = {}

    for name, (pipe, params) in candidates.items():
        cv_res = cross_validate(
            pipe, X_train, y_train, cv=cv,
            scoring={"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"},
            return_train_score=True,
        )
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe
        y_pred_test = pipe.predict(X_test)
        y_pred_train = pipe.predict(X_train)

        metrics = {
            "cv_r2": round(float(np.mean(cv_res["test_r2"])), 4),
            "cv_mae": round(float(-np.mean(cv_res["test_mae"])), 2),
            "cv_rmse": round(float(-np.mean(cv_res["test_rmse"])), 2),
            "train_r2": round(float(r2_score(y_train, y_pred_train)), 4),
            "test_r2": round(float(r2_score(y_test, y_pred_test)), 4),
            "test_mae": round(float(mean_absolute_error(y_test, y_pred_test)), 2),
            "test_rmse": round(float(root_mean_squared_error(y_test, y_pred_test)), 2),
        }
        leaderboard.append({"model": name, **metrics})

        if log_mlflow:
            run_params = {**params, "random_state": RANDOM_STATE, "data_sha256": val_report.data_sha256[:12]}
            run_ids[name] = log_experiment_run(
                experiment_name=MLFLOW_EXPERIMENT_NAME,
                run_name=name,
                params=run_params,
                metrics=metrics,
                tags={"domain": "health_insurance", "sdg": "SDG3_SDG1"},
                tracking_uri_override=tracking_uri_override,
            )

    leaderboard.sort(key=lambda r: r["cv_rmse"])
    champ_row = leaderboard[0]
    champion_name = champ_row["model"]
    champion = fitted_models[champion_name]
    logger.info("Champion selected by CV RMSE: %s (cv_rmse=%.2f, test_r2=%.4f)", champion_name, champ_row["cv_rmse"], champ_row["test_r2"])

    # Quantile regression (P10-P90) with ordered interval guard
    q10_pipe = Pipeline([
        ("feat", InsuranceFeatureEngineer()),
        ("prep", _build_preprocessor(use_poly=False)),
        ("reg", LGBMRegressor(
            objective="quantile", alpha=QUANTILE_LOW, n_estimators=220, max_depth=4,
            learning_rate=0.04, random_state=RANDOM_STATE, verbose=-1,
        )),
    ])
    q90_pipe = Pipeline([
        ("feat", InsuranceFeatureEngineer()),
        ("prep", _build_preprocessor(use_poly=False)),
        ("reg", LGBMRegressor(
            objective="quantile", alpha=QUANTILE_HIGH, n_estimators=220, max_depth=4,
            learning_rate=0.04, random_state=RANDOM_STATE, verbose=-1,
        )),
    ])
    q10_pipe.fit(X_train, y_train)
    q90_pipe.fit(X_train, y_train)

    y_test_pred = champion.predict(X_test)
    q10_preds = q10_pipe.predict(X_test)
    q90_preds = q90_pipe.predict(X_test)
    ordered_intervals = [format_prediction_interval(lo, pt, hi) for lo, pt, hi in zip(q10_preds, y_test_pred, q90_preds)]
    lo_bound = np.asarray([iv.low for iv in ordered_intervals], dtype=float)
    hi_bound = np.asarray([iv.high for iv in ordered_intervals], dtype=float)

    # Unsupervised cohort segmentation & DBSCAN OOD bundle (target-blind on X_train only)
    cluster_bundle, sil_score, dbi_score, db_outliers = _fit_clusters_and_outliers(X_train)

    # Permutation importance on holdout grouped by raw inputs
    perm = permutation_importance(champion, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE, scoring="r2")
    raw_imp = {col: max(0.0, float(val)) for col, val in zip(INSURANCE_RAW_COLUMNS, perm.importances_mean)}
    imp_sum = max(1e-9, sum(raw_imp.values()))
    feature_weights = [
        {"feature": k, "weight_pct": round(v / imp_sum * 100.0, 2)}
        for k, v in sorted(raw_imp.items(), key=lambda kv: kv[1], reverse=True)
    ]

    # Automated 4-gate safety audit (blocks release on failure)
    g1 = check_generalization_gap(
        "Generalization Gap (Train vs Test R2)",
        champ_row["train_r2"], champ_row["test_r2"], max_gap=SAFETY_MAX_R2_GAP, min_test_score=SAFETY_MIN_TEST_R2,
    )
    low_prof = pd.DataFrame([{"age": 28, "sex": "female", "bmi": 22.5, "children": 0, "smoker": "no", "region": "southwest"}])
    high_prof = pd.DataFrame([{"age": 28, "sex": "female", "bmi": 35.0, "children": 0, "smoker": "yes", "region": "southwest"}])
    g2 = check_monotonic_pair(
        "SDG-3 Domain Invariant (Smoker+Obese > Non-Smoker Normal)",
        champion.predict, low_prof, high_prof, min_delta=SAFETY_MIN_MONOTONIC_DELTA,
    )
    g3 = check_no_nan_inf("Finite Predictions on Holdout", champion.predict, X_test)
    g4, interval_coverage = check_quantile_calibration(
        "Quantile Interval Calibration (P10-P90 Target ~80%)",
        y_test.to_numpy(dtype=float), lo_bound, hi_bound,
        min_coverage=CALIBRATION_MIN_COVERAGE, max_coverage=CALIBRATION_MAX_COVERAGE,
    )
    safety_gates = [g1.to_dict(), g2.to_dict(), g3.to_dict(), g4.to_dict()]
    production_ready = all(gate["passed"] for gate in safety_gates)

    fairness_sex = regression_subgroup_audit(X_test, "sex", y_test.to_numpy(dtype=float), y_test_pred)
    fairness_region = regression_subgroup_audit(X_test, "region", y_test.to_numpy(dtype=float), y_test_pred)

    card: dict[str, Any] = {
        "domain": "insurance",
        "title": "HealthCost Guard (SDG 3 & SDG 1)",
        "production_ready": production_ready,
        "champion_model": champion_name,
        "champion_run_id": run_ids.get(champion_name),
        "dataset": {
            "raw_rows": val_report.raw_rows,
            "deduplicated_rows": val_report.valid_rows,
            "duplicate_indices_removed": val_report.duplicate_indices,
            "data_sha256": val_report.data_sha256,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "random_state": RANDOM_STATE,
        },
        "validation_report": val_report.to_dict(),
        "metrics": champ_row,
        "interval_coverage_80pct": round(interval_coverage, 4),
        "clustering": {
            "k": KMEANS_CLUSTERS,
            "silhouette": round(sil_score, 4),
            "davies_bouldin": round(dbi_score, 4),
            "dbscan_eps": DBSCAN_EPS,
            "dbscan_min_samples": DBSCAN_MIN_SAMPLES,
            "dbscan_outliers_train": db_outliers,
            "cluster_names": {str(k): v for k, v in cluster_bundle.cluster_names.items()},
            "cluster_cols": cluster_bundle.cluster_cols,
        },
        "feature_weights": feature_weights,
        "leaderboard": leaderboard,
        "safety_gates": safety_gates,
        "fairness_audit": {"sex": fairness_sex, "region": fairness_region},
    }

    if not production_ready:
        failed = [g["name"] for g in safety_gates if not g["passed"]]
        logger.error("Safety gate failure blocked champion artifact promotion: %s", failed)
        raise RuntimeError(f"Champion model failed safety gates: {failed}")

    card_path = out_dir / "model_card.json"
    card_path.write_text(json.dumps(card, indent=2, allow_nan=False), encoding="utf-8")

    joblib.dump(champion, out_dir / "champion_regressor.joblib")
    joblib.dump(q10_pipe, out_dir / "quantile_p10.joblib")
    joblib.dump(q90_pipe, out_dir / "quantile_p90.joblib")
    joblib.dump(cluster_bundle, out_dir / "phenotype_clusterer.joblib")

    if log_mlflow:
        champ_run_id = log_experiment_run(
            experiment_name=MLFLOW_EXPERIMENT_NAME,
            run_name=f"CHAMPION_{champion_name}",
            params={
                "champion": champion_name,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "random_state": RANDOM_STATE,
                "data_sha256": val_report.data_sha256[:12],
            },
            metrics={
                "test_r2": champ_row["test_r2"],
                "test_mae": champ_row["test_mae"],
                "test_rmse": champ_row["test_rmse"],
                "p10_p90_coverage": round(interval_coverage, 4),
                "cluster_silhouette": round(sil_score, 4),
            },
            tags={"stage": "champion", "sdg": "SDG3", "production_ready": "true"},
            model=champion,
            registered_model_name=MLFLOW_CHAMPION_MODEL_NAME,
            artifact_files=[val_report_path, card_path],
            tracking_uri_override=tracking_uri_override,
        )
        card["champion_run_id"] = champ_run_id
        card_path.write_text(json.dumps(card, indent=2, allow_nan=False), encoding="utf-8")

    return card


if __name__ == "__main__":
    summary = run_insurance_pipeline(log_mlflow=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "leaderboard"}, indent=2, allow_nan=False))
