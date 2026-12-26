from __future__ import annotations

import json
import logging
from importlib.metadata import version
from itertools import product
import mlflow
from mlflow.models import infer_signature
from xgboost import XGBRegressor
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.logging_config import configure_logging
from src.common.mlflow_utils import configure_mlflow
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
    INSURANCE_RAW_COLUMNS,
    INSURANCE_TARGET_COLUMN,
    MLFLOW_CHAMPION_MODEL_NAME,
    MLFLOW_EXPERIMENT_NAME,
    PATHS,
    RANDOM_STATE,
    SAFETY_MAX_R2_GAP,
    SAFETY_MIN_MONOTONIC_DELTA,
    SAFETY_MIN_TEST_R2,
    SIM_AGE_Q1,
    SIM_AGE_Q3,
    TEST_SIZE,
    VAL_SIZE,
    WHO_OBESE_BMI,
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


def make_poly_preprocessor(columns=POLY_NUMERIC_COLUMNS) -> ColumnTransformer:
    """Standardize polynomial/interaction terms and indicator-encode categoricals (fit strictly on train)."""
    ohe = OneHotEncoder(
        categories=[list(ALLOWED_SEX), list(ALLOWED_SMOKER), list(ALLOWED_REGION)],
        drop="first",
        handle_unknown="error",
        sparse_output=False,
    )
    ct = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), columns),
            ("cat", ohe, ["sex", "smoker", "region"]),
        ],
        remainder="drop",
    )
    ct.set_output(transform="pandas")
    return ct


def _make_strat_labels(df_in: pd.DataFrame, y_series: pd.Series, bins: int = CHARGE_QUARTILE_BINS) -> pd.Series:
    return (
        df_in["smoker"].astype(str)
        + "_"
        + pd.qcut(y_series, q=bins, labels=False, duplicates="drop").astype(str)
    )


def _evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
    }


def run_insurance_pipeline() -> dict[str, Any]:
    """Train, validate, safety-gate, and register HealthCost Guard MLv2 regression pipeline."""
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

    configure_mlflow()
    experiment = MLFLOW_EXPERIMENT_NAME + "_MLv2"
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(PATHS.mlflow_artifacts_dir / experiment).as_uri())
    mlflow.set_experiment(experiment)

    # Each candidate sees exactly the same rows. Score only the winner on holdout.
    candidates = []
    for degree in (1, 2):
        columns = [c for c in POLY_NUMERIC_COLUMNS if degree == 2 or not c.endswith("_sq")]
        for interaction in (False, True):
            features = [c for c in columns if interaction or c != "smoker_x_bmi"]
            pipe = Pipeline([("feat", InsuranceFeatureEngineer()), ("prep", make_poly_preprocessor(features)),
                             ("reg", LinearRegression())])
            candidates.append(("Polynomial_Regression", pipe, {"degree": degree, "interaction": interaction}))
    for depth, trees, rate, penalty in product((2, 3, 4), (100, 300), (0.03, 0.1), (1., 5.)):
        params = dict(max_depth=depth, n_estimators=trees, learning_rate=rate, reg_lambda=penalty)
        reg = XGBRegressor(**params, objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=1,
                           tree_method="hist")
        candidates.append(("XGBoost", Pipeline([("prep", make_raw_preprocessor()), ("reg", reg)]), params))

    leaderboard = []
    best = {}
    with mlflow.start_run(run_name="Selection MLv2") as selection:
        selection_id = selection.info.run_id
        mlflow.log_params(dict(seed=RANDOM_STATE, test_fraction=TEST_SIZE, validation_fraction_of_dev=VAL_SIZE,
                               quartiles=CHARGE_QUARTILE_BINS, train_rows=len(X_tr), val_rows=len(X_val),
                               dev_rows=len(X_dev), test_rows=len(X_test), data_sha256=val_report.data_sha256))
        mlflow.log_artifact(str(PATHS.repo_root / "docs" / "MLv2.md"))
        mlflow.log_dict({"train": list(map(int, X_tr.index)), "validation": list(map(int, X_val.index)),
                         "test": list(map(int, X_test.index))}, "split_indices.json")
        for family, pipe, params in candidates:
            with mlflow.start_run(run_name=f"{family} " + " ".join(f"{k}={v}" for k,v in params.items()), nested=True) as trial:
                pipe.fit(X_tr, y_tr)
                scores = {}
                for label, inputs, target in (("train", X_tr, y_tr), ("val", X_val, y_val)):
                    pred = pipe.predict(inputs)
                    scores.update({label + "_" + k: v for k,v in _evaluate_predictions(target, pred).items()})
                scores["val_rmse"] = float(root_mean_squared_error(y_val, pred))
                mlflow.log_params({"family": family, **params})
                mlflow.log_metrics(scores)
                mlflow.log_dict({k: str(v) for k,v in pipe.get_params(deep=True).items()}, "pipeline_parameters.json")
                if family == "XGBoost":
                    mlflow.log_text(pipe[-1].get_booster().save_config(), "effective_xgboost_config.json")
                row = {"model": family, **params, **scores, "run_id": trial.info.run_id}
                leaderboard.append(row)
                if family not in best or row["val_rmse"] < best[family][0]["val_rmse"]:
                    best[family] = (row, pipe)
        leaderboard.sort(key=lambda r: r["val_rmse"])
        mlflow.log_dict({"candidates": leaderboard}, "validation_comparison.json")
        # Isolate each tuned parameter while keeping its family peers at their best values.
        comparisons = []
        for family, (winner, _) in best.items():
            keys = ("degree", "interaction") if family == "Polynomial_Regression" else (
                "max_depth", "n_estimators", "learning_rate", "reg_lambda")
            for key in keys:
                for row in leaderboard:
                    if row["model"] == family and all(row[k] == winner[k] for k in keys if k != key):
                        comparisons.append({"family": family, "parameter": key, "value": row[key],
                                            "selected_value": winner[key], "val_rmse_usd": row["val_rmse"],
                                            "extra_rmse_usd": row["val_rmse"] - winner["val_rmse"],
                                            "run_id": row["run_id"]})
        mlflow.log_table(pd.DataFrame(comparisons), "parameter_effects.json")
        # Sensitivity of the evaluation protocol. These folds stay inside development data.
        sensitivity = []
        for family, (_, template) in best.items():
            for seed, fraction, bins in [(RANDOM_STATE, VAL_SIZE, CHARGE_QUARTILE_BINS),
                                         (7, VAL_SIZE, CHARGE_QUARTILE_BINS),
                                         (RANDOM_STATE, 0.25, CHARGE_QUARTILE_BINS),
                                         (RANDOM_STATE, VAL_SIZE, 3)]:
                strata = _make_strat_labels(X_dev, y_dev, bins)
                if strata.value_counts().min() < 2:
                    sensitivity.append({"model": family, "split_seed": seed, "val_fraction": fraction,
                                        "stratification_bins": bins, "status": "insufficient rows per stratum"})
                    continue
                xa, xb, ya, yb = train_test_split(
                    X_dev, y_dev, test_size=fraction, random_state=seed,
                    stratify=strata)
                fitted = clone(template).fit(xa, ya)
                sensitivity.append({"model": family, "split_seed": seed, "val_fraction": fraction,
                                    "stratification_bins": bins, "rows": len(xb), "status": "evaluated",
                                    **_evaluate_predictions(yb, fitted.predict(xb))})
        mlflow.log_table(pd.DataFrame(sensitivity), "split_sensitivity.json")
        mlflow.set_tag("selected_trial", leaderboard[0]["run_id"])
    champion_name = leaderboard[0]["model"]
    selected, template = best[champion_name]
    champion_pipe = clone(template).fit(X_dev, y_dev)
    baseline_row, baseline_template = best["Polynomial_Regression"]
    baseline_pipe = champion_pipe if champion_name == "Polynomial_Regression" else clone(baseline_template).fit(X_dev, y_dev)
    y_test_arr = y_test.to_numpy(dtype=float)
    y_test_pred = champion_pipe.predict(X_test)
    champion_row = {**selected, "dev_r2": float(r2_score(y_dev, champion_pipe.predict(X_dev))),
                    **{"test_" + k: v for k,v in _evaluate_predictions(y_test_arr, y_test_pred).items()}}
    min_test_r2_floor = SAFETY_MIN_TEST_R2

    g1 = check_generalization_gap(
        "Generalization Gap (Dev vs Test R2)",
        champion_row["dev_r2"],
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
        "title": "HealthCost Guard MLv2",
        "production_ready": production_ready,
        "champion_model": champion_name,
        "champion_run_id": selected["run_id"],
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
        "selection_run_id": selection_id,
        "tuning_best_params": {k: v[0] for k,v in best.items()},
        "tuning_child_runs_total": len(candidates),
        "leaderboard": sorted((v[0] for v in best.values()), key=lambda r: r["val_rmse"]),
        "safety_gates": [g.to_dict() for g in safety_gates],
        "fairness_audit": fairness_audit,
        "feature_weights": feature_weights,
        "reference_comparisons": {
            "age_q1_27_vs_q3_51": ref_age_shift,
            "smoking_no_vs_yes": ref_smoker_shift,
        },
    }

    card_path = out_dir / "model_card.json"
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name=f"Evaluation {champion_name}") as run:
        model_card["champion_run_id"] = run.info.run_id
        mlflow.set_tags({"selection_run_id": selection_id, "selected_trial": selected["run_id"]})
        mlflow.log_params({"model": champion_name, "gap_limit": SAFETY_MAX_R2_GAP,
                           "test_r2_floor": min_test_r2_floor, "minimum_delta_usd": SAFETY_MIN_MONOTONIC_DELTA})
        mlflow.log_metrics({k: v for k,v in champion_row.items() if k.startswith(("test_", "val_"))})
        gap = abs(champion_row["dev_r2"] - champion_row["test_r2"])
        delta = float(champion_pipe.predict(high_case)[0] - champion_pipe.predict(low_case)[0])
        gates = []
        for limit, floor, minimum in [(SAFETY_MAX_R2_GAP, min_test_r2_floor, SAFETY_MIN_MONOTONIC_DELTA),
                                      (0.01, min_test_r2_floor, SAFETY_MIN_MONOTONIC_DELTA),
                                      (SAFETY_MAX_R2_GAP, 0.90, SAFETY_MIN_MONOTONIC_DELTA),
                                      (SAFETY_MAX_R2_GAP, min_test_r2_floor, 35000)]:
            gates.append({"gap_limit": limit, "minimum_test_r2": floor, "minimum_delta_usd": minimum,
                          "would_export": bool(gap <= limit and champion_row["test_r2"] >= floor
                                               and delta >= minimum and g3.passed)})
        mlflow.log_table(pd.DataFrame(gates), "gate_sensitivity.json")
        mlflow.log_dict(model_card, "model_card.json")
        mlflow.log_artifact(str(val_report_path))
        residuals = pd.DataFrame({"region": X_test.region, "absolute_error_usd": abs(y_test_arr-y_test_pred)})
        mlflow.log_dict(residuals.groupby("region").absolute_error_usd.describe().to_dict("index"),
                        "regional_error_distribution.json")
        if not production_ready:
            raise RuntimeError(f"Export blocked: {model_card['safety_gates']}")
        mlflow.sklearn.log_model(champion_pipe, name="champion_model", registered_model_name=MLFLOW_CHAMPION_MODEL_NAME,
                                 skops_trusted_types=(["xgboost.core.Booster", "xgboost.sklearn.XGBRegressor"]
                                                      if champion_name == "XGBoost" else
                                                      ["src.features.insurance_features.InsuranceFeatureEngineer"]),
                                 signature=infer_signature(X_dev, champion_pipe.predict(X_dev)),
                                 pip_requirements=[f"{lib}=={version(lib)}" for lib in
                                                   ("scikit-learn", "numpy", "pandas", "xgboost", "skops", "cloudpickle")],
                                 code_paths=[str(PATHS.repo_root / "src")])
        joblib.dump(champion_pipe, out_dir / "champion_regressor.joblib")
        joblib.dump(baseline_pipe, out_dir / "baseline_regressor.joblib")
        card_path.write_text(json.dumps(model_card, indent=2, allow_nan=False), encoding="utf-8")

    return model_card


if __name__ == "__main__":
    card = run_insurance_pipeline()
    print(json.dumps(card, indent=2))
