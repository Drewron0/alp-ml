from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from xgboost import XGBRegressor

from src.common.logging_config import configure_logging
from src.common.mlflow_utils import log_experiment_run, log_parent_with_child_runs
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
    DBSCAN_SWEEP_EPS,
    DBSCAN_SWEEP_MIN_SAMPLES,
    INSURANCE_RAW_COLUMNS,
    INSURANCE_TARGET_COLUMN,
    KMEANS_CLUSTERS,
    KMEANS_N_INIT,
    KMEANS_SWEEP_RANGE,
    MLFLOW_CHAMPION_MODEL_NAME,
    MLFLOW_EXPERIMENT_NAME,
    PATHS,
    QUANTILE_HIGH,
    QUANTILE_LOW,
    RANDOM_STATE,
    SAFETY_MAX_R2_GAP,
    SAFETY_MIN_MONOTONIC_DELTA,
    SAFETY_MIN_TEST_R2,
    TEST_SIZE,
)
from src.features.insurance_features import InsuranceFeatureEngineer
from src.models.cluster_ood import DensityOODClusterBundle
from src.models.quantile_guard import format_prediction_interval
from src.validation.insurance_validator import validate_training_dataframe

configure_logging()
logger = logging.getLogger(__name__)


# Preprocessing builders isolated per pipeline

def _build_raw_preprocessor() -> ColumnTransformer:
    ohe = OneHotEncoder(
        categories=[list(ALLOWED_SEX), list(ALLOWED_SMOKER), list(ALLOWED_REGION)],
        handle_unknown="error",
        sparse_output=False,
    )
    ct = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ["age", "bmi", "children"]),
            ("cat", ohe, ["sex", "smoker", "region"]),
        ],
        remainder="drop",
    )
    ct.set_output(transform="pandas")
    return ct


def _build_engineered_preprocessor(use_poly: bool = False) -> ColumnTransformer:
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


def _candidate_specs() -> dict[str, dict[str, Any]]:
    return {
        "OLS_RawBaseline": {
            "pipeline": Pipeline([
                ("prep", _build_raw_preprocessor()),
                ("reg", LinearRegression()),
            ]),
            "grid": None,
            "base_params": {"family": "raw_linear_baseline", "engineered_features": False},
        },
        "OLS_WithFeatures": {
            "pipeline": Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_engineered_preprocessor(use_poly=False)),
                ("reg", LinearRegression()),
            ]),
            "grid": None,
            "base_params": {"family": "engineered_linear", "engineered_features": True},
        },
        "Poly2_Ridge": {
            "pipeline": Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_engineered_preprocessor(use_poly=True)),
                ("reg", Ridge(random_state=RANDOM_STATE)),
            ]),
            "grid": {"reg__alpha": [0.1, 1.0, 10.0, 100.0]},
            "base_params": {"family": "polynomial_ridge", "degree": 2, "engineered_features": True},
        },
        "SVR_RBF_LogTarget": {
            "pipeline": Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_engineered_preprocessor(use_poly=False)),
                ("reg", TransformedTargetRegressor(
                    regressor=SVR(kernel="rbf"),
                    func=np.log1p,
                    inverse_func=np.expm1,
                )),
            ]),
            "grid": {
                "reg__regressor__C": [5.0, 15.0, 30.0],
                "reg__regressor__epsilon": [0.04, 0.08, 0.15],
            },
            "base_params": {"family": "svm", "kernel": "rbf", "log_target": True, "engineered_features": True},
        },
        "RandomForest": {
            "pipeline": Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_engineered_preprocessor(use_poly=False)),
                ("reg", RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)),
            ]),
            "grid": {
                "reg__max_depth": [3, 4, 5, 7],
                "reg__min_samples_leaf": [4, 8],
            },
            "base_params": {"family": "random_forest", "n_estimators": 300, "engineered_features": True},
        },
        "XGBoost": {
            "pipeline": Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_engineered_preprocessor(use_poly=False)),
                ("reg", XGBRegressor(
                    n_estimators=260,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )),
            ]),
            "grid": {
                "reg__max_depth": [2, 3, 4],
                "reg__learning_rate": [0.03, 0.05],
                "reg__reg_lambda": [1.0, 2.0],
            },
            "base_params": {
                "family": "xgboost",
                "n_estimators": 260,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "engineered_features": True,
            },
        },
        "LightGBM": {
            "pipeline": Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_engineered_preprocessor(use_poly=False)),
                ("reg", LGBMRegressor(
                    n_estimators=240,
                    min_child_samples=18,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=RANDOM_STATE,
                    verbose=-1,
                )),
            ]),
            "grid": {
                "reg__max_depth": [3, 4],
                "reg__num_leaves": [8, 12],
                "reg__learning_rate": [0.03, 0.05],
            },
            "base_params": {
                "family": "lightgbm",
                "n_estimators": 240,
                "min_child_samples": 18,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "engineered_features": True,
            },
        },
        "CatBoost": {
            "pipeline": Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_engineered_preprocessor(use_poly=False)),
                ("reg", CatBoostRegressor(
                    iterations=350,
                    learning_rate=0.04,
                    random_seed=RANDOM_STATE,
                    verbose=0,
                )),
            ]),
            "grid": {
                "reg__depth": [3, 4, 5],
                "reg__l2_leaf_reg": [3.0, 5.0],
            },
            "base_params": {
                "family": "catboost",
                "iterations": 350,
                "learning_rate": 0.04,
                "engineered_features": True,
            },
        },
        "MLP_NeuralNet": {
            "pipeline": Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_engineered_preprocessor(use_poly=False)),
                ("reg", MLPRegressor(
                    activation="relu",
                    max_iter=1200,
                    early_stopping=True,
                    random_state=RANDOM_STATE,
                )),
            ]),
            "grid": {
                "reg__hidden_layer_sizes": [(64, 32), (128, 64)],
                "reg__alpha": [0.5, 1.0],
            },
            "base_params": {
                "family": "ann",
                "activation": "relu",
                "max_iter": 1200,
                "early_stopping": True,
                "engineered_features": True,
            },
        },
    }


def _evaluate_candidate(
    name: str,
    spec: dict[str, Any],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: KFold,
) -> tuple[Pipeline, dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    pipe = spec["pipeline"]
    grid = spec["grid"]
    base_params = dict(spec["base_params"])
    scoring = {"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}

    child_runs: list[dict[str, Any]] = []
    if grid is None:
        cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        pipe.fit(X_train, y_train)
        best_pipe = pipe
        best_params = dict(base_params)
        cv_r2 = float(np.mean(cv_res["test_r2"]))
        cv_mae = float(-np.mean(cv_res["test_mae"]))
        cv_rmse = float(-np.mean(cv_res["test_rmse"]))
        cv_rmse_std = float(np.std(-cv_res["test_rmse"]))
    else:
        search = GridSearchCV(
            estimator=pipe,
            param_grid=grid,
            cv=cv,
            scoring=scoring,
            refit="rmse",
            return_train_score=False,
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        best_idx = int(search.best_index_)
        best_pipe = search.best_estimator_
        cv_res_all = search.cv_results_

        for idx, cand_params in enumerate(cv_res_all["params"]):
            cleaned_c = {k.replace("reg__regressor__", "").replace("reg__", ""): v for k, v in cand_params.items()}
            c_metrics = {
                "cv_rmse": round(float(-cv_res_all["mean_test_rmse"][idx]), 2),
                "cv_rmse_std": round(float(cv_res_all["std_test_rmse"][idx]), 2),
                "cv_mae": round(float(-cv_res_all["mean_test_mae"][idx]), 2),
                "cv_r2": round(float(cv_res_all["mean_test_r2"][idx]), 4),
            }
            child_runs.append({
                "run_name": f"{name}_cand_{idx:02d}",
                "params": {**base_params, **cleaned_c, "selected": idx == best_idx},
                "metrics": c_metrics,
                "tags": {"search_candidate": "true", "model": name},
            })

        best_cleaned = {k.replace("reg__regressor__", "").replace("reg__", ""): v for k, v in search.best_params_.items()}
        best_params = {**base_params, **best_cleaned}
        cv_r2 = float(cv_res_all["mean_test_r2"][best_idx])
        cv_mae = float(-cv_res_all["mean_test_mae"][best_idx])
        cv_rmse = float(-cv_res_all["mean_test_rmse"][best_idx])
        cv_rmse_std = float(cv_res_all["std_test_rmse"][best_idx])

    y_pred_train = best_pipe.predict(X_train)
    y_pred_test = best_pipe.predict(X_test)
    metrics = {
        "cv_r2": round(cv_r2, 4),
        "cv_mae": round(cv_mae, 2),
        "cv_rmse": round(cv_rmse, 2),
        "cv_rmse_std": round(cv_rmse_std, 2),
        "train_r2": round(float(r2_score(y_train, y_pred_train)), 4),
        "test_r2": round(float(r2_score(y_test, y_pred_test)), 4),
        "test_mae": round(float(mean_absolute_error(y_test, y_pred_test)), 2),
        "test_rmse": round(float(root_mean_squared_error(y_test, y_pred_test)), 2),
    }
    return best_pipe, metrics, best_params, child_runs


def _save_kdistance_plot(scaled_train: np.ndarray, out_path: Path) -> dict[str, float]:
    nn = NearestNeighbors(n_neighbors=DBSCAN_MIN_SAMPLES).fit(scaled_train)
    dists, _ = nn.kneighbors(scaled_train)
    kth = np.sort(dists[:, -1])

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(np.arange(len(kth)), kth, color="#0B5C55", linewidth=1.6, label=f"{DBSCAN_MIN_SAMPLES}-NN distance")
    ax.axhline(DBSCAN_EPS, color="#BE123C", linestyle="--", linewidth=1.2, label=f"Selected eps = {DBSCAN_EPS}")
    ax.set_title("DBSCAN Sorted k-Distance Plot (5D Standardized Training Space)")
    ax.set_xlabel("Sorted Training Observations")
    ax.set_ylabel(f"{DBSCAN_MIN_SAMPLES}-NN Euclidean Distance")
    ax.legend(frameon=False)
    plt.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)

    return {
        "p90_kdist": round(float(np.percentile(kth, 90)), 4),
        "p95_kdist": round(float(np.percentile(kth, 95)), 4),
        "p99_kdist": round(float(np.percentile(kth, 99)), 4),
    }


def _fit_clusters_and_outliers(
    X_train: pd.DataFrame,
    out_dir: Path,
    data_sha: str,
    log_mlflow: bool,
    tracking_uri_override: str | None,
) -> tuple[DensityOODClusterBundle, dict[str, Any]]:
    cluster_cols = ["age", "bmi", "children", "is_smoker", "smoker_x_bmi"]
    eng_train = InsuranceFeatureEngineer().fit_transform(X_train)[cluster_cols]
    scaler = StandardScaler()
    scaled_train = scaler.fit_transform(eng_train)

    # Empirical K-Means k-sweep logged to MLflow
    kmeans_sweep: list[dict[str, Any]] = []
    km_children: list[dict[str, Any]] = []
    for k in KMEANS_SWEEP_RANGE:
        km = KMeans(n_clusters=k, n_init=KMEANS_N_INIT, random_state=RANDOM_STATE)
        labels_k = km.fit_predict(scaled_train)
        sil = float(silhouette_score(scaled_train, labels_k))
        dbi = float(davies_bouldin_score(scaled_train, labels_k))
        row = {"k": int(k), "silhouette": round(sil, 4), "davies_bouldin": round(dbi, 4)}
        kmeans_sweep.append(row)
        km_children.append({
            "run_name": f"KMeans_k{k}",
            "params": {"k": k, "n_init": KMEANS_N_INIT, "random_state": RANDOM_STATE},
            "metrics": {"silhouette": round(sil, 4), "davies_bouldin": round(dbi, 4)},
            "tags": {"sweep": "kmeans_k"},
        })

    selected_k_row = next(r for r in kmeans_sweep if r["k"] == KMEANS_CLUSTERS)
    cluster_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=KMEANS_CLUSTERS, n_init=KMEANS_N_INIT, random_state=RANDOM_STATE)),
    ])
    cluster_pipe.fit(eng_train)
    labels_train = cluster_pipe.predict(eng_train)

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

    # DBSCAN sensitivity sweep + k-distance elbow artifact
    kdist_path = out_dir / "dbscan_kdistance.png"
    kdist_stats = _save_kdistance_plot(scaled_train, kdist_path)

    db_sweep: list[dict[str, Any]] = []
    db_children: list[dict[str, Any]] = []
    selected_outliers = 0
    for eps_val in DBSCAN_SWEEP_EPS:
        for min_s in DBSCAN_SWEEP_MIN_SAMPLES:
            db_labels = DBSCAN(eps=eps_val, min_samples=min_s).fit_predict(scaled_train)
            n_out = int(np.sum(db_labels == -1))
            n_clusters = int(len(set(db_labels) - {-1}))
            ratio = round(n_out / max(1, len(scaled_train)) * 100.0, 2)
            row = {
                "eps": float(eps_val),
                "min_samples": int(min_s),
                "outliers": n_out,
                "outlier_pct": ratio,
                "clusters_found": n_clusters,
            }
            db_sweep.append(row)
            if eps_val == DBSCAN_EPS and min_s == DBSCAN_MIN_SAMPLES:
                selected_outliers = n_out
            db_children.append({
                "run_name": f"DBSCAN_eps{eps_val}_min{min_s}",
                "params": {"eps": eps_val, "min_samples": min_s},
                "metrics": {"outliers": float(n_out), "outlier_pct": ratio, "clusters_found": float(n_clusters)},
                "tags": {"sweep": "dbscan_sensitivity"},
            })

    if log_mlflow:
        log_parent_with_child_runs(
            experiment_name=MLFLOW_EXPERIMENT_NAME,
            parent_run_name="Unsupervised_KMeans_Sweep",
            parent_params={"selected_k": KMEANS_CLUSTERS, "data_sha256": data_sha[:12]},
            parent_metrics={
                "selected_silhouette": selected_k_row["silhouette"],
                "selected_davies_bouldin": selected_k_row["davies_bouldin"],
            },
            child_runs=km_children,
            tags={"domain": "health_insurance", "stage": "unsupervised_sweep"},
            tracking_uri_override=tracking_uri_override,
        )
        log_parent_with_child_runs(
            experiment_name=MLFLOW_EXPERIMENT_NAME,
            parent_run_name="DBSCAN_OOD_Sensitivity",
            parent_params={"selected_eps": DBSCAN_EPS, "selected_min_samples": DBSCAN_MIN_SAMPLES, "data_sha256": data_sha[:12]},
            parent_metrics={"selected_outliers": float(selected_outliers), **kdist_stats},
            child_runs=db_children,
            tags={"domain": "health_insurance", "stage": "dbscan_sweep"},
            artifact_files=[kdist_path],
            tracking_uri_override=tracking_uri_override,
        )

    bundle = DensityOODClusterBundle(
        cluster_pipe=cluster_pipe,
        scaled_reference=scaled_train,
        cluster_cols=cluster_cols,
        cluster_names=cluster_names,
        eps=DBSCAN_EPS,
    )
    clustering_summary = {
        "k": KMEANS_CLUSTERS,
        "silhouette": selected_k_row["silhouette"],
        "davies_bouldin": selected_k_row["davies_bouldin"],
        "kmeans_sweep": kmeans_sweep,
        "selection_rationale": "k=2 maximizes binary silhouette separation, whereas k=4 separates distinct smoker/BMI/age clinical risk cohorts cleanly.",
        "dbscan_eps": DBSCAN_EPS,
        "dbscan_min_samples": DBSCAN_MIN_SAMPLES,
        "dbscan_outliers_train": selected_outliers,
        "dbscan_sweep": db_sweep,
        "dbscan_kdistance_stats": kdist_stats,
        "dbscan_kdistance_artifact": kdist_path.name,
        "cluster_names": {str(k): v for k, v in cluster_names.items()},
        "cluster_cols": cluster_cols,
    }
    return bundle, clustering_summary


def run_insurance_pipeline(
    data_path: Path | None = None,
    model_dir: Path | None = None,
    log_mlflow: bool = True,
    tracking_uri_override: str | None = None,
) -> dict[str, Any]:
    """Execute validation, GridSearchCV tournament with MLflow child runs, sweeps, safety gates, and registry."""
    src_path = data_path or PATHS.raw_insurance_csv
    out_dir = model_dir or PATHS.insurance_model_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading dataset from %s", src_path)
    raw_df = pd.read_csv(src_path)
    df, val_report = validate_training_dataframe(raw_df, allow_extra_columns=False)
    val_report_path = out_dir / "validation_report.json"
    val_report_path.write_text(json.dumps(val_report.to_dict(), indent=2, allow_nan=False), encoding="utf-8")

    X = df[INSURANCE_RAW_COLUMNS]
    y = df[INSURANCE_TARGET_COLUMN].astype(float)
    strat_bins = df["smoker"].astype(str) + "_" + pd.qcut(y, q=CHARGE_QUARTILE_BINS, labels=False).astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=strat_bins
    )

    train_records = pd.concat([X_train, y_train], axis=1)
    test_records = pd.concat([X_test, y_test], axis=1)
    overlap = _row_hashes(train_records).intersection(_row_hashes(test_records))
    if overlap or not set(X_train.index).isdisjoint(X_test.index):
        raise RuntimeError(f"Zero-leakage invariant violated: {len(overlap)} overlapping records across train/test.")

    specs = _candidate_specs()
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    leaderboard: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}
    tuning_best_params: dict[str, dict[str, Any]] = {}
    run_ids: dict[str, str] = {}
    total_child_runs = 0

    for name, spec in specs.items():
        best_pipe, metrics, best_params, child_runs = _evaluate_candidate(
            name, spec, X_train, y_train, X_test, y_test, cv
        )
        fitted_models[name] = best_pipe
        tuning_best_params[name] = best_params
        total_child_runs += len(child_runs)
        leaderboard.append({"model": name, **metrics})

        if log_mlflow:
            parent_params = {**best_params, "random_state": RANDOM_STATE, "data_sha256": val_report.data_sha256[:12]}
            if child_runs:
                run_ids[name] = log_parent_with_child_runs(
                    experiment_name=MLFLOW_EXPERIMENT_NAME,
                    parent_run_name=name,
                    parent_params=parent_params,
                    parent_metrics=metrics,
                    child_runs=child_runs,
                    tags={"domain": "health_insurance", "sdg": "SDG3_SDG1"},
                    tracking_uri_override=tracking_uri_override,
                )
            else:
                run_ids[name] = log_experiment_run(
                    experiment_name=MLFLOW_EXPERIMENT_NAME,
                    run_name=name,
                    params=parent_params,
                    metrics=metrics,
                    tags={"domain": "health_insurance", "sdg": "SDG3_SDG1"},
                    tracking_uri_override=tracking_uri_override,
                )

    raw_baseline_row = next(r for r in leaderboard if r["model"] == "OLS_RawBaseline")
    engineered_leaderboard = sorted(
        [r for r in leaderboard if r["model"] != "OLS_RawBaseline"],
        key=lambda r: r["cv_rmse"],
    )
    champ_row = engineered_leaderboard[0]
    champion_name = champ_row["model"]
    champion = fitted_models[champion_name]

    full_leaderboard = [*engineered_leaderboard, raw_baseline_row]
    logger.info(
        "Raw OLS CV RMSE=%.2f (R2=%.4f) -> Champion '%s' CV RMSE=%.2f (R2=%.4f) across %d tuning child runs",
        raw_baseline_row["cv_rmse"], raw_baseline_row["cv_r2"],
        champion_name, champ_row["cv_rmse"], champ_row["cv_r2"], total_child_runs,
    )

    # Quantile regression (P10-P90) logged cleanly with ordered interval guard
    q10_pipe = Pipeline([
        ("feat", InsuranceFeatureEngineer()),
        ("prep", _build_engineered_preprocessor(use_poly=False)),
        ("reg", LGBMRegressor(
            objective="quantile", alpha=QUANTILE_LOW, n_estimators=220, max_depth=4,
            num_leaves=12, min_child_samples=18, learning_rate=0.04, random_state=RANDOM_STATE, verbose=-1,
        )),
    ])
    q90_pipe = Pipeline([
        ("feat", InsuranceFeatureEngineer()),
        ("prep", _build_engineered_preprocessor(use_poly=False)),
        ("reg", LGBMRegressor(
            objective="quantile", alpha=QUANTILE_HIGH, n_estimators=220, max_depth=4,
            num_leaves=12, min_child_samples=18, learning_rate=0.04, random_state=RANDOM_STATE, verbose=-1,
        )),
    ])
    q10_pipe.fit(X_train, y_train)
    q90_pipe.fit(X_train, y_train)

    y_test_pred = champion.predict(X_test)
    ordered_intervals = [
        format_prediction_interval(lo, pt, hi)
        for lo, pt, hi in zip(q10_pipe.predict(X_test), y_test_pred, q90_pipe.predict(X_test))
    ]
    lo_bound = np.asarray([iv.low for iv in ordered_intervals], dtype=float)
    hi_bound = np.asarray([iv.high for iv in ordered_intervals], dtype=float)

    cluster_bundle, clustering_summary = _fit_clusters_and_outliers(
        X_train, out_dir, val_report.data_sha256, log_mlflow, tracking_uri_override
    )

    perm = permutation_importance(champion, X_test, y_test, n_repeats=15, random_state=RANDOM_STATE, scoring="r2")
    raw_imp = {col: max(0.0, float(val)) for col, val in zip(INSURANCE_RAW_COLUMNS, perm.importances_mean)}
    imp_sum = max(1e-9, sum(raw_imp.values()))
    feature_weights = [
        {"feature": k, "weight_pct": round(v / imp_sum * 100.0, 2)}
        for k, v in sorted(raw_imp.items(), key=lambda kv: kv[1], reverse=True)
    ]

    # Automated 4-gate safety audit grounded in raw baseline & 95% binomial CI
    min_required_r2 = max(SAFETY_MIN_TEST_R2, round(raw_baseline_row["cv_r2"] + 0.05, 4))
    g1 = check_generalization_gap(
        "Generalization Gap (Train vs Test R2)",
        champ_row["train_r2"], champ_row["test_r2"], max_gap=SAFETY_MAX_R2_GAP, min_test_score=min_required_r2,
    )
    low_prof = pd.DataFrame([{"age": 28, "sex": "female", "bmi": 22.5, "children": 0, "smoker": "no", "region": "southwest"}])
    high_prof = pd.DataFrame([{"age": 28, "sex": "female", "bmi": 35.0, "children": 0, "smoker": "yes", "region": "southwest"}])
    g2 = check_monotonic_pair(
        "SDG-3 Domain Invariant (Smoker+Obese > Non-Smoker Normal)",
        champion.predict, low_prof, high_prof, min_delta=SAFETY_MIN_MONOTONIC_DELTA,
    )
    g3 = check_no_nan_inf("Finite Predictions on Holdout", champion.predict, X_test)
    g4, interval_coverage = check_quantile_calibration(
        "Quantile Interval Calibration (95% Binomial Band 75%-85%)",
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
            "source_name": "Medical Cost Personal Datasets (Lantz / Choi, ODbL synthetic benchmark)",
            "raw_rows": val_report.raw_rows,
            "deduplicated_rows": val_report.valid_rows,
            "duplicate_indices_removed": val_report.duplicate_indices,
            "data_sha256": val_report.data_sha256,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "random_state": RANDOM_STATE,
        },
        "validation_report": val_report.to_dict(),
        "raw_baseline_metrics": raw_baseline_row,
        "metrics": champ_row,
        "tuning_best_params": tuning_best_params,
        "tuning_child_runs_total": total_child_runs,
        "interval_coverage_80pct": round(interval_coverage, 4),
        "clustering": clustering_summary,
        "feature_weights": feature_weights,
        "leaderboard": full_leaderboard,
        "safety_gates": safety_gates,
        "fairness_audit": {"sex": fairness_sex, "region": fairness_region},
        "external_behavior_check": {
            "source": "CDC BRFSS 2020 (10 Alabama, 6 Arizona)",
            "check_type": "Qualitative behavioral monotonicity sanity check (no ground-truth charges column)",
        },
    }

    if not production_ready:
        failed = [g["name"] for g in safety_gates if not g["passed"]]
        logger.error("Safety gate failure blocked champion promotion: %s", failed)
        raise RuntimeError(f"Champion model failed safety gates: {failed}")

    card_path = out_dir / "model_card.json"
    card_path.write_text(json.dumps(card, indent=2, allow_nan=False), encoding="utf-8")

    joblib.dump(champion, out_dir / "champion_regressor.joblib")
    joblib.dump(q10_pipe, out_dir / "quantile_p10.joblib")
    joblib.dump(q90_pipe, out_dir / "quantile_p90.joblib")
    joblib.dump(cluster_bundle, out_dir / "phenotype_clusterer.joblib")

    if log_mlflow:
        log_experiment_run(
            experiment_name=MLFLOW_EXPERIMENT_NAME,
            run_name="Quantile_P10_P90_Interval",
            params={"low_alpha": QUANTILE_LOW, "high_alpha": QUANTILE_HIGH, "n_estimators": 220, "max_depth": 4, "learning_rate": 0.04},
            metrics={"holdout_coverage": round(interval_coverage, 4)},
            tags={"domain": "health_insurance", "stage": "quantile_interval"},
            tracking_uri_override=tracking_uri_override,
        )
        champ_run_id = log_experiment_run(
            experiment_name=MLFLOW_EXPERIMENT_NAME,
            run_name=f"CHAMPION_{champion_name}",
            params={
                "champion": champion_name,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "random_state": RANDOM_STATE,
                "raw_ols_cv_rmse": raw_baseline_row["cv_rmse"],
                "data_sha256": val_report.data_sha256[:12],
            },
            metrics={
                "test_r2": champ_row["test_r2"],
                "test_mae": champ_row["test_mae"],
                "test_rmse": champ_row["test_rmse"],
                "p10_p90_coverage": round(interval_coverage, 4),
                "cluster_silhouette": clustering_summary["silhouette"],
            },
            tags={"stage": "champion", "sdg": "SDG3", "production_ready": "true"},
            model=champion,
            registered_model_name=MLFLOW_CHAMPION_MODEL_NAME,
            artifact_files=[val_report_path, card_path, out_dir / "dbscan_kdistance.png"],
            tracking_uri_override=tracking_uri_override,
        )
        card["champion_run_id"] = champ_run_id
        card_path.write_text(json.dumps(card, indent=2, allow_nan=False), encoding="utf-8")

    return card


if __name__ == "__main__":
    summary = run_insurance_pipeline(log_mlflow=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "leaderboard"}, indent=2, allow_nan=False))
