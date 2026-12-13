from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.cluster import DBSCAN, KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import (
    davies_bouldin_score,
    mean_absolute_error,
    root_mean_squared_error,
    r2_score,
    silhouette_score,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from src.common.mlflow_utils import log_experiment_run
from src.common.safety import (
    check_generalization_gap,
    check_monotonic_pair,
    check_no_nan_inf,
    regression_subgroup_audit,
)
from src.features.insurance_features import (
    INSURANCE_RAW_COLUMNS,
    InsuranceFeatureEngineer,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = REPO_ROOT / "data" / "raw" / "insurance" / "insurance.csv"
MODEL_DIR = REPO_ROOT / "models" / "insurance"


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
    ct = ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )
    ct.set_output(transform="pandas")
    return ct


def run_insurance_pipeline(log_mlflow: bool = True) -> dict[str, Any]:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    raw_df = pd.read_csv(DATA_PATH)
    n_raw = len(raw_df)
    df = raw_df.drop_duplicates().reset_index(drop=True)
    n_dedup = len(df)

    X = df[INSURANCE_RAW_COLUMNS]
    y = df["charges"].astype(float)

    # Stratified split on smoker + cost quartiles to preserve heavy right tail
    strat_bins = df["smoker"].astype(str) + "_" + pd.qcut(y, q=4, labels=False).astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=strat_bins
    )

    candidates: dict[str, tuple[Pipeline, dict[str, Any]]] = {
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
                ("reg", Ridge(alpha=10.0, random_state=42)),
            ]),
            {"family": "polynomial_ridge", "alpha": 10.0, "degree": 2},
        ),
        "SVR_RBF_LogTarget": (
            Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_preprocessor(use_poly=False)),
                ("reg", TransformedTargetRegressor(
                    regressor=SVR(kernel="rbf", C=15.0, epsilon=0.08),
                    func=np.log1p,
                    inverse_func=np.expm1,
                )),
            ]),
            {"family": "svm", "kernel": "rbf", "C": 15.0, "log_target": True},
        ),
        "RandomForest": (
            Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_preprocessor(use_poly=False)),
                ("reg", RandomForestRegressor(
                    n_estimators=300, max_depth=7, min_samples_leaf=4, random_state=42, n_jobs=-1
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
                    random_state=42, n_jobs=-1,
                )),
            ]),
            {"family": "xgboost", "n_estimators": 260, "max_depth": 3, "lr": 0.04},
        ),
        "LightGBM": (
            Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_preprocessor(use_poly=False)),
                ("reg", LGBMRegressor(
                    n_estimators=240, max_depth=4, num_leaves=12, learning_rate=0.04,
                    min_child_samples=18, subsample=0.85, colsample_bytree=0.85,
                    random_state=42, verbose=-1,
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
                    l2_leaf_reg=5.0, random_seed=42, verbose=0,
                )),
            ]),
            {"family": "catboost", "iterations": 350, "depth": 4, "lr": 0.04},
        ),
        "MLP_NeuralNet": (
            Pipeline([
                ("feat", InsuranceFeatureEngineer()),
                ("prep", _build_preprocessor(use_poly=False)),
                ("reg", MLPRegressor(
                    hidden_layer_sizes=(64, 32), activation="relu", alpha=1.0,
                    max_iter=1200, early_stopping=True, random_state=42,
                )),
            ]),
            {"family": "ann", "hidden": "(64,32)", "alpha": 1.0},
        ),
    }

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    leaderboard = []
    fitted_models: dict[str, Pipeline] = {}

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
            log_experiment_run(
                experiment_name="sdg3_health_insurance_cost",
                run_name=name,
                params=params,
                metrics=metrics,
                tags={"domain": "health_insurance", "sdg": "SDG3_SDG1"},
            )

    leaderboard.sort(key=lambda r: r["cv_rmse"])
    champion_name = leaderboard[0]["model"]
    champion = fitted_models[champion_name]

    # Quantile uncertainty models (10th / 90th percentiles -> 80% interval)
    q10_pipe = Pipeline([
        ("feat", InsuranceFeatureEngineer()),
        ("prep", _build_preprocessor(use_poly=False)),
        ("reg", LGBMRegressor(
            objective="quantile", alpha=0.10, n_estimators=220, max_depth=4,
            num_leaves=12, learning_rate=0.04, min_child_samples=16, random_state=42, verbose=-1
        )),
    ])
    q90_pipe = Pipeline([
        ("feat", InsuranceFeatureEngineer()),
        ("prep", _build_preprocessor(use_poly=False)),
        ("reg", LGBMRegressor(
            objective="quantile", alpha=0.90, n_estimators=220, max_depth=4,
            num_leaves=12, learning_rate=0.04, min_child_samples=16, random_state=42, verbose=-1
        )),
    ])
    q10_pipe.fit(X_train, y_train)
    q90_pipe.fit(X_train, y_train)
    p10_test = q10_pipe.predict(X_test)
    p90_test = q90_pipe.predict(X_test)
    lo_bound = np.minimum(p10_test, p90_test)
    hi_bound = np.maximum(p10_test, p90_test)
    interval_coverage = float(np.mean((y_test.values >= lo_bound) & (y_test.values <= hi_bound)))

    # Unsupervised Patient Risk Phenotypes (KMeans + DBSCAN validation)
    cluster_cols = ["age", "bmi", "children", "is_smoker", "smoker_x_bmi"]
    eng_train = InsuranceFeatureEngineer().fit_transform(X_train)[cluster_cols]
    eng_all = InsuranceFeatureEngineer().fit_transform(X)[cluster_cols]
    cluster_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("kmeans", KMeans(n_clusters=4, n_init=20, random_state=42)),
    ])
    cluster_pipe.fit(eng_train)
    labels_all = cluster_pipe.predict(eng_all)
    scaled_all = cluster_pipe.named_steps["scaler"].transform(eng_all)
    sil_score = float(silhouette_score(scaled_all, labels_all))
    dbi_score = float(davies_bouldin_score(scaled_all, labels_all))

    dbscan = DBSCAN(eps=0.95, min_samples=12)
    db_labels = dbscan.fit_predict(scaled_all)
    db_anomalies = int(np.sum(db_labels == -1))

    # Name the 4 clusters dynamically by mean charges & smoker rate
    prof_df = df.copy()
    prof_df["cluster"] = labels_all
    cluster_names: dict[int, str] = {}
    used_ins_names: set[str] = set()
    for cid, grp in prof_df.groupby("cluster"):
        sr = (grp["smoker"] == "yes").mean()
        mean_bmi = grp["bmi"].mean()
        mean_age = grp["age"].mean()
        mean_ch = grp["children"].mean()
        if sr > 0.5 and mean_bmi >= 29.5:
            cname = "Critical NCD Synergy (Smoker + Elevated BMI)"
        elif sr > 0.5:
            cname = "Tobacco Risk Cohort (Smoker, Moderate BMI)"
        elif mean_age >= 44:
            cname = "Mature Preventive Cohort (Non-Smoker)"
        elif mean_ch >= 1.4:
            cname = "Family Baseline Cohort (Non-Smoker w/ Dependents)"
        else:
            cname = "Young Low-Risk Cohort (Non-Smoker)"
        if cname in used_ins_names:
            cname = f"{cname} #{int(cid)}"
        used_ins_names.add(cname)
        cluster_names[int(cid)] = cname

    # Permutation importance on holdout test (grouped by raw input column!)
    perm = permutation_importance(
        champion, X_test, y_test, n_repeats=15, random_state=42, scoring="r2"
    )
    raw_imp = {col: max(0.0, float(val)) for col, val in zip(INSURANCE_RAW_COLUMNS, perm.importances_mean)}
    imp_sum = max(1e-9, sum(raw_imp.values()))
    feature_weights = [
        {"feature": k, "weight_pct": round(v / imp_sum * 100.0, 2)}
        for k, v in sorted(raw_imp.items(), key=lambda kv: kv[1], reverse=True)
    ]

    # Safety & Sanity Gates
    champ_row = leaderboard[0]
    y_test_pred = champion.predict(X_test)
    g1 = check_generalization_gap(
        "Generalization Gap (Train vs Test R2)",
        champ_row["train_r2"], champ_row["test_r2"], max_gap=0.06, min_test_score=0.84
    )
    low_prof = pd.DataFrame([{"age": 28, "sex": "female", "bmi": 22.5, "children": 0, "smoker": "no", "region": "southwest"}])
    high_prof = pd.DataFrame([{"age": 28, "sex": "female", "bmi": 35.0, "children": 0, "smoker": "yes", "region": "southwest"}])
    g2 = check_monotonic_pair(
        "SDG-3 Domain Invariant (Smoker+Obese > Non-Smoker Normal)",
        champion.predict, low_prof, high_prof, min_delta=15000.0
    )
    g3 = check_no_nan_inf("Finite Predictions on Holdout", champion.predict, X_test)
    g4_ok = 0.65 <= interval_coverage <= 0.95
    safety_gates = [
        {"name": g1.name, "passed": g1.passed, "detail": g1.detail},
        {"name": g2.name, "passed": g2.passed, "detail": g2.detail},
        {"name": g3.name, "passed": g3.passed, "detail": g3.detail},
        {
            "name": "Quantile Interval Calibration (P10-P90 Target ~80%)",
            "passed": g4_ok,
            "detail": f"empirical_coverage={interval_coverage*100:.1f}%",
        },
    ]

    # Subgroup fairness audit
    fairness_sex = regression_subgroup_audit(X_test, "sex", y_test.values, y_test_pred)
    fairness_region = regression_subgroup_audit(X_test, "region", y_test.values, y_test_pred)

    # Register Champion in MLflow
    if log_mlflow:
        log_experiment_run(
            experiment_name="sdg3_health_insurance_cost",
            run_name=f"CHAMPION_{champion_name}",
            params={"champion": champion_name, "n_train": len(X_train), "n_test": len(X_test)},
            metrics={
                "test_r2": champ_row["test_r2"],
                "test_mae": champ_row["test_mae"],
                "test_rmse": champ_row["test_rmse"],
                "p10_p90_coverage": round(interval_coverage, 4),
                "cluster_silhouette": round(sil_score, 4),
            },
            tags={"stage": "champion", "sdg": "SDG3"},
            model=champion,
            registered_model_name="HealthCostGuardChampion",
        )

    # Save artifacts cleanly
    joblib.dump(champion, MODEL_DIR / "champion_regressor.joblib")
    joblib.dump(q10_pipe, MODEL_DIR / "quantile_p10.joblib")
    joblib.dump(q90_pipe, MODEL_DIR / "quantile_p90.joblib")
    joblib.dump(cluster_pipe, MODEL_DIR / "phenotype_clusterer.joblib")

    card = {
        "domain": "insurance",
        "title": "HealthCost Guard (SDG 3 & SDG 1)",
        "champion_model": champion_name,
        "dataset": {
            "raw_rows": n_raw,
            "deduplicated_rows": n_dedup,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
        },
        "metrics": champ_row,
        "interval_coverage_80pct": round(interval_coverage, 4),
        "clustering": {
            "k": 4,
            "silhouette": round(sil_score, 4),
            "davies_bouldin": round(dbi_score, 4),
            "dbscan_outliers": db_anomalies,
            "cluster_names": cluster_names,
            "cluster_cols": cluster_cols,
        },
        "feature_weights": feature_weights,
        "leaderboard": leaderboard,
        "safety_gates": safety_gates,
        "fairness_audit": {"sex": fairness_sex, "region": fairness_region},
    }
    (MODEL_DIR / "model_card.json").write_text(json.dumps(card, indent=2), encoding="utf-8")
    return card


if __name__ == "__main__":
    summary = run_insurance_pipeline(log_mlflow=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "leaderboard"}, indent=2))
