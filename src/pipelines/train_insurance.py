from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.logging_config import configure_logging
from src.common.mlflow_utils import log_experiment_run, log_parent_with_child_runs
from src.common.safety import (
    check_generalization_gap,
    check_monotonic_pair,
    check_no_nan_inf,
    regression_subgroup_audit,
)
from src.config import (
    ALLOWED_REGION,
    ALLOWED_SEX,
    ALLOWED_SMOKER,
    CHARGE_QUARTILE_BINS,
    CV_FOLDS,
    INSURANCE_RAW_COLUMNS,
    INSURANCE_TARGET_COLUMN,
    LASSO_ALPHAS,
    MLFLOW_CHAMPION_MODEL_NAME,
    MLFLOW_EXPERIMENT_NAME,
    PATHS,
    RANDOM_STATE,
    RIDGE_ALPHAS,
    SAFETY_MAX_R2_GAP,
    SAFETY_MIN_MONOTONIC_DELTA,
    SAFETY_MIN_TEST_R2,
    SIM_AGE_Q1,
    SIM_AGE_Q3,
    TEST_SIZE,
    VAL_SIZE,
    WHO_OBESE_BMI,
    get_mlflow_tracking_uri,
)
from src.features.insurance_features import InsuranceFeatureEngineer, compare_two_profiles
from src.validation.insurance_validator import validate_training_dataframe

logger = logging.getLogger(__name__)

POLY_NUMERIC_COLUMNS: list[str] = ["age", "bmi", "children", "age_sq", "bmi_sq", "smoker_x_bmi"]
STALE_EXTRA_ARTIFACTS: tuple[str, ...] = (
    "quantile_p10.joblib",
    "quantile_p90.joblib",
    "phenotype_clusterer.joblib",
    "dbscan_kdistance.png",
)


def make_raw_preprocessor() -> ColumnTransformer:
    """Standardize raw numerical predictors and indicator-encode categoricals with reference categories."""
    ohe = OneHotEncoder(
        categories=[list(ALLOWED_SEX), list(ALLOWED_SMOKER), list(ALLOWED_REGION)],
        drop="first",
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


def make_poly_preprocessor() -> ColumnTransformer:
    """Standardize polynomial/interaction terms and indicator-encode categoricals (fit strictly on train)."""
    ohe = OneHotEncoder(
        categories=[list(ALLOWED_SEX), list(ALLOWED_SMOKER), list(ALLOWED_REGION)],
        drop="first",
        handle_unknown="error",
        sparse_output=False,
    )
    ct = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), POLY_NUMERIC_COLUMNS),
            ("cat", ohe, ["sex", "smoker", "region"]),
        ],
        remainder="drop",
    )
    ct.set_output(transform="pandas")
    return ct


def _make_strat_labels(df_in: pd.DataFrame, y_series: pd.Series) -> pd.Series:
    return (
        df_in["smoker"].astype(str)
        + "_"
        + pd.qcut(y_series, q=CHARGE_QUARTILE_BINS, labels=False, duplicates="drop").astype(str)
    )


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
    }


def _tune_penalized_model(
    model_name: str,
    make_estimator: Any,
    alphas: tuple[float, ...],
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> tuple[Pipeline, float, dict[str, Any], list[dict[str, Any]]]:
    """Evaluate all alpha candidates on 855 train -> 214 validation rows and prepare MLflow child runs."""
    best_pipe: Pipeline | None = None
    best_alpha: float = alphas[0]
    best_rmse: float = float("inf")
    child_specs: list[dict[str, Any]] = []

    for alpha in alphas:
        pipe = Pipeline([
            ("feat", InsuranceFeatureEngineer()),
            ("prep", make_poly_preprocessor()),
            ("reg", make_estimator(alpha)),
        ])
        pipe.fit(X_tr, y_tr)
        val_metrics = _evaluate_predictions(y_val.to_numpy(dtype=float), pipe.predict(X_val))
        tr_metrics = _evaluate_predictions(y_tr.to_numpy(dtype=float), pipe.predict(X_tr))
        reg_step = pipe.named_steps["reg"]
        n_zero = int(np.sum(np.isclose(reg_step.coef_, 0.0, atol=1e-9)))
        params = {
            "family": model_name.lower(),
            "alpha": float(alpha),
            "poly_terms": "age_sq,bmi_sq,smoker_x_bmi",
            "n_zero_coefs": n_zero,
        }
        child_specs.append({
            "run_name": f"{model_name}_alpha_{alpha}",
            "params": params,
            "metrics": {
                "train_rmse": tr_metrics["rmse"],
                "val_r2": val_metrics["r2"],
                "val_mae": val_metrics["mae"],
                "val_rmse": val_metrics["rmse"],
                "n_zero_coefs": float(n_zero),
            },
        })
        if val_metrics["rmse"] < best_rmse:
            best_rmse = val_metrics["rmse"]
            best_alpha = float(alpha)
            best_pipe = pipe

    assert best_pipe is not None
    best_reg = best_pipe.named_steps["reg"]
    best_params = {
        "family": model_name.lower(),
        "alpha": best_alpha,
        "poly_terms": "age_sq,bmi_sq,smoker_x_bmi",
        "n_zero_coefs": int(np.sum(np.isclose(best_reg.coef_, 0.0, atol=1e-9))),
    }
    return best_pipe, best_alpha, best_params, child_specs


def run_insurance_pipeline() -> dict[str, Any]:
    """Train, validate, safety-gate, and register HealthCost Guard 4-model regression pipeline."""
    configure_logging()
    raw_path = PATHS.raw_insurance_csv
    if not raw_path.exists():
        raise FileNotFoundError(f"Insurance dataset not found at {raw_path}")

    logger.info("Loading dataset from %s", raw_path)
    raw_df = pd.read_csv(raw_path)
    df, val_report = validate_training_dataframe(raw_df)

    out_dir = PATHS.insurance_model_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale_name in STALE_EXTRA_ARTIFACTS:
        stale_path = out_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()

    val_report_path = out_dir / "validation_report.json"
    val_report_path.write_text(json.dumps(val_report.to_dict(), indent=2), encoding="utf-8")

    X = df[INSURANCE_RAW_COLUMNS].copy()
    y = df[INSURANCE_TARGET_COLUMN].astype(float).copy()

    # Stage 1: Stratified 80:20 dev (1,069) vs holdout test (268)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=_make_strat_labels(df, y)
    )
    assert set(X_dev.index).isdisjoint(X_test.index), "Data leakage between dev and holdout splits!"

    # Stage 2: Stratified 80:20 train (855) vs validation (214) on development rows (Proposal ML v2)
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_dev, y_dev, test_size=VAL_SIZE, random_state=RANDOM_STATE, stratify=_make_strat_labels(X_dev, y_dev)
    )
    assert set(X_tr.index).isdisjoint(X_val.index), "Data leakage between train and validation splits!"

    model_templates: dict[str, tuple[Pipeline, dict[str, Any]]] = {
        "OLS_LinearRegression": (
            Pipeline([("prep", make_raw_preprocessor()), ("reg", LinearRegression())]),
            {"family": "ols_linear_baseline", "engineered_features": False, "encoding": "indicator_drop_first"},
        ),
        "Polynomial_Regression": (
            Pipeline([("feat", InsuranceFeatureEngineer()), ("prep", make_poly_preprocessor()), ("reg", LinearRegression())]),
            {"family": "polynomial_interaction", "poly_terms": "age_sq,bmi_sq,smoker_x_bmi", "encoding": "indicator_drop_first"},
        ),
    }

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    leaderboard: list[dict[str, Any]] = []
    dev_fitted_models: dict[str, Pipeline] = {}
    tuned_best_params: dict[str, dict[str, Any]] = {}
    run_id_by_model: dict[str, str] = {}
    total_tuning_child_runs = 0
    dataset_tags = {
        "domain": "insurance",
        "sdg": "SDG3.4_SDG3.8_SDG1.3",
        "proposal_scope": "Proposal_ML_v2_4_Models",
        "data_sha256": val_report.data_sha256,
        "random_state": str(RANDOM_STATE),
    }

    def _record_model_entry(
        model_name: str,
        template_pipe: Pipeline,
        params: dict[str, Any],
        child_specs: list[dict[str, Any]] | None = None,
    ) -> None:
        nonlocal total_tuning_child_runs
        # 1. Fit strictly on 855 train -> score 214 validation (Proposal ML v2 §2.3.1)
        val_pipe = clone(template_pipe).fit(X_tr, y_tr)
        val_scores = _evaluate_predictions(y_val.to_numpy(dtype=float), val_pipe.predict(X_val))

        # 2. Supplementary 5-fold CV diagnostic on 1,069 dev rows
        cv_out = cross_validate(
            clone(template_pipe),
            X_dev,
            y_dev,
            cv=cv,
            scoring={"r2": "r2", "mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"},
            n_jobs=1,
        )

        # 3. Retrain on all 1,069 dev rows -> score 268 holdout test once
        dev_pipe = clone(template_pipe).fit(X_dev, y_dev)
        dev_fitted_models[model_name] = dev_pipe
        dev_scores = _evaluate_predictions(y_dev.to_numpy(dtype=float), dev_pipe.predict(X_dev))
        test_scores = _evaluate_predictions(y_test.to_numpy(dtype=float), dev_pipe.predict(X_test))

        row = {
            "model": model_name,
            "val_r2": val_scores["r2"],
            "val_mae": val_scores["mae"],
            "val_rmse": val_scores["rmse"],
            "cv_r2": round(float(np.mean(cv_out["test_r2"])), 4),
            "cv_mae": round(float(-np.mean(cv_out["test_mae"])), 2),
            "cv_rmse": round(float(-np.mean(cv_out["test_rmse"])), 2),
            "train_r2": dev_scores["r2"],
            "test_r2": test_scores["r2"],
            "test_mae": test_scores["mae"],
            "test_rmse": test_scores["rmse"],
            "n_zero_coefs": int(params.get("n_zero_coefs", 0)),
        }
        leaderboard.append(row)
        tuned_best_params[model_name] = dict(params)

        parent_metrics = {k: float(v) for k, v in row.items() if isinstance(v, (int, float))}
        if child_specs:
            total_tuning_child_runs += len(child_specs)
            run_id = log_parent_with_child_runs(
                experiment_name=MLFLOW_EXPERIMENT_NAME,
                parent_run_name=model_name,
                parent_params={**params, "train_rows": len(X_tr), "val_rows": len(X_val), "dev_rows": len(X_dev), "test_rows": len(X_test)},
                parent_metrics=parent_metrics,
                child_runs=child_specs,
                tags={**dataset_tags, "model_family": str(params.get("family", model_name))},
            )
        else:
            run_id = log_experiment_run(
                experiment_name=MLFLOW_EXPERIMENT_NAME,
                run_name=model_name,
                params={**params, "train_rows": len(X_tr), "val_rows": len(X_val), "dev_rows": len(X_dev), "test_rows": len(X_test)},
                metrics=parent_metrics,
                tags={**dataset_tags, "model_family": str(params.get("family", model_name))},
            )
        run_id_by_model[model_name] = run_id

    for m_name, (tmpl, params) in model_templates.items():
        _record_model_entry(m_name, tmpl, params)

    _, ridge_alpha, ridge_params, ridge_children = _tune_penalized_model(
        "Ridge_Regression",
        lambda a: Ridge(alpha=float(a), random_state=RANDOM_STATE),
        RIDGE_ALPHAS,
        X_tr,
        y_tr,
        X_val,
        y_val,
    )
    _record_model_entry(
        "Ridge_Regression",
        Pipeline([
            ("feat", InsuranceFeatureEngineer()),
            ("prep", make_poly_preprocessor()),
            ("reg", Ridge(alpha=ridge_alpha, random_state=RANDOM_STATE)),
        ]),
        ridge_params,
        child_specs=ridge_children,
    )

    _, lasso_alpha, lasso_params, lasso_children = _tune_penalized_model(
        "Lasso_Regression",
        lambda a: Lasso(alpha=float(a), max_iter=10000, random_state=RANDOM_STATE),
        LASSO_ALPHAS,
        X_tr,
        y_tr,
        X_val,
        y_val,
    )
    _record_model_entry(
        "Lasso_Regression",
        Pipeline([
            ("feat", InsuranceFeatureEngineer()),
            ("prep", make_poly_preprocessor()),
            ("reg", Lasso(alpha=lasso_alpha, max_iter=10000, random_state=RANDOM_STATE)),
        ]),
        lasso_params,
        child_specs=lasso_children,
    )

    # Sort strictly by 214-row validation RMSE (Proposal ML v2 §2.3.1)
    leaderboard.sort(key=lambda r: r["val_rmse"])
    champion_row = leaderboard[0]
    champion_name = champion_row["model"]
    champion_pipe = dev_fitted_models[champion_name]
    baseline_pipe = dev_fitted_models["OLS_LinearRegression"]
    baseline_row = next(r for r in leaderboard if r["model"] == "OLS_LinearRegression")

    logger.info(
        "OLS Val RMSE=%.2f -> Champion '%s' Val RMSE=%.2f (Test R2=%.4f, Test RMSE=%.2f) across %d tuning child runs",
        baseline_row["val_rmse"],
        champion_name,
        champion_row["val_rmse"],
        champion_row["test_r2"],
        champion_row["test_rmse"],
        total_tuning_child_runs,
    )

    # Evaluate champion on holdout test set and run 3 automated Safety Gates
    y_test_arr = y_test.to_numpy(dtype=float)
    y_test_pred = champion_pipe.predict(X_test)
    min_test_r2_floor = round(max(SAFETY_MIN_TEST_R2, baseline_row["val_r2"] + 0.05), 4)

    g1 = check_generalization_gap(
        "Generalization Gap (Dev vs Test R2)",
        champion_row["train_r2"],
        champion_row["test_r2"],
        max_gap=SAFETY_MAX_R2_GAP,
        min_test_score=min_test_r2_floor,
    )
    low_case = pd.DataFrame([{"age": 28, "sex": "female", "bmi": 22.5, "children": 0, "smoker": "no", "region": "southwest"}])
    high_case = pd.DataFrame([{"age": 28, "sex": "female", "bmi": 35.0, "children": 0, "smoker": "yes", "region": "southwest"}])
    g2 = check_monotonic_pair(
        "Clinical Domain Invariant (Smoker+Obese > Non-Smoker Normal)",
        champion_pipe.predict,
        low_case,
        high_case,
        min_delta=SAFETY_MIN_MONOTONIC_DELTA,
    )
    g3 = check_no_nan_inf("Finite Predictions on Holdout", champion_pipe.predict, X_test)

    safety_gates = [g1, g2, g3]
    production_ready = all(g.passed for g in safety_gates)

    # Extended Subgroup Fairness Audit across sex, region, and smoker x BMI category (Proposal ML v2 §2.3.2)
    audit_meta = X_test.copy()
    audit_meta["smoking_bmi"] = np.where(
        audit_meta["smoker"] == "yes",
        np.where(audit_meta["bmi"] >= WHO_OBESE_BMI, "smoker_obese (BMI>=30)", "smoker_nonobese (BMI<30)"),
        np.where(audit_meta["bmi"] >= WHO_OBESE_BMI, "nonsmoker_obese (BMI>=30)", "nonsmoker_nonobese (BMI<30)"),
    )
    fairness_audit = {
        "sex": regression_subgroup_audit(audit_meta, "sex", y_test_arr, y_test_pred),
        "region": regression_subgroup_audit(audit_meta, "region", y_test_arr, y_test_pred),
        "smoking_bmi": regression_subgroup_audit(audit_meta, "smoking_bmi", y_test_arr, y_test_pred),
    }

    # Global permutation attribution across raw predictors
    perm = permutation_importance(
        champion_pipe, X_test, y_test_arr, n_repeats=12, random_state=RANDOM_STATE, n_jobs=1
    )
    raw_imp = np.maximum(0.0, perm.importances_mean)
    imp_sum = float(np.sum(raw_imp)) or 1.0
    feature_weights = [
        {"feature": col, "weight_pct": round(float(val / imp_sum * 100.0), 2)}
        for col, val in sorted(zip(INSURANCE_RAW_COLUMNS, raw_imp), key=lambda x: x[1], reverse=True)
    ]

    # Reference hypothetical comparisons documented in Proposal ML v2 §3.2
    ref_base = {"age": SIM_AGE_Q1, "sex": "female", "bmi": 29.0, "children": 1, "smoker": "no", "region": "southeast"}
    ref_age_shift = compare_two_profiles(
        ref_base, {**ref_base, "age": SIM_AGE_Q3}, champion_pipe.predict
    )
    ref_smoker_shift = compare_two_profiles(
        ref_base, {**ref_base, "smoker": "yes"}, champion_pipe.predict
    )

    model_card = {
        "domain": "insurance",
        "title": "HealthCost Guard — 4-Model Regression Suite (Proposal ML v2)",
        "production_ready": production_ready,
        "champion_model": champion_name,
        "champion_run_id": run_id_by_model.get(champion_name, ""),
        "dataset": {
            "source_name": "Medical Cost Personal Datasets (Lantz / Choi, ODbL synthetic benchmark)",
            "raw_rows": val_report.raw_rows,
            "deduplicated_rows": val_report.valid_rows,
            "duplicate_indices_removed": val_report.duplicate_indices,
            "data_sha256": val_report.data_sha256,
            "train_rows": len(X_tr),
            "val_rows": len(X_val),
            "dev_rows": len(X_dev),
            "test_rows": len(X_test),
            "random_state": RANDOM_STATE,
        },
        "validation_report": val_report.to_dict(),
        "raw_baseline_metrics": baseline_row,
        "metrics": champion_row,
        "tuning_best_params": tuned_best_params,
        "tuning_child_runs_total": total_tuning_child_runs,
        "leaderboard": leaderboard,
        "safety_gates": [g.to_dict() for g in safety_gates],
        "fairness_audit": fairness_audit,
        "feature_weights": feature_weights,
        "reference_comparisons": {
            "age_q1_27_vs_q3_51": ref_age_shift,
            "smoking_no_vs_yes": ref_smoker_shift,
        },
    }

    card_path = out_dir / "model_card.json"
    card_path.write_text(json.dumps(model_card, indent=2, allow_nan=False), encoding="utf-8")

    if not production_ready:
        logger.error("Safety gate check failed; blocking model artifact promotion.")
        raise RuntimeError(f"HealthCost Guard failed automated safety gates: {model_card['safety_gates']}")

    joblib.dump(champion_pipe, out_dir / "champion_regressor.joblib")
    joblib.dump(baseline_pipe, out_dir / "baseline_regressor.joblib")

    import mlflow
    import mlflow.sklearn

    mlflow.set_tracking_uri(get_mlflow_tracking_uri())
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"Production_{champion_name}") as run:
        mlflow.log_params({**tuned_best_params[champion_name], "dev_rows": len(X_dev), "test_rows": len(X_test)})
        mlflow.log_metrics({
            "val_rmse": champion_row["val_rmse"],
            "test_r2": champion_row["test_r2"],
            "test_mae": champion_row["test_mae"],
            "test_rmse": champion_row["test_rmse"],
        })
        mlflow.log_artifact(str(card_path))
        mlflow.log_artifact(str(val_report_path))
        mlflow.sklearn.log_model(
            sk_model=champion_pipe,
            name="champion_model",
            registered_model_name=MLFLOW_CHAMPION_MODEL_NAME,
            skops_trusted_types=["src.features.insurance_features.InsuranceFeatureEngineer"],
        )
        model_card["champion_run_id"] = run.info.run_id
        card_path.write_text(json.dumps(model_card, indent=2, allow_nan=False), encoding="utf-8")

    return model_card


if __name__ == "__main__":
    card = run_insurance_pipeline()
    print(json.dumps(card, indent=2))
