from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from xgboost import XGBClassifier, XGBRegressor

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "dataset.csv"
MLRUNS_DIR = ROOT / "mlruns"
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
BEST_MODEL_FILE = ROOT / "best_model.txt"
EXPERIMENT_NAME = "xgboost-exercise"

PARAM_GRID = [
    {"n_estimators": 50, "max_depth": 3, "learning_rate": 0.1},
    {"n_estimators": 100, "max_depth": 3, "learning_rate": 0.1},
    {"n_estimators": 200, "max_depth": 4, "learning_rate": 0.05},
    {"n_estimators": 150, "max_depth": 5, "learning_rate": 0.08},
    {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.03},
]


def detect_task(y: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    unique_vals = y.dropna().unique()
    if len(unique_vals) <= 20 and all(float(v).is_integer() for v in unique_vals):
        return "classification"
    return "regression"


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Place your CSV file at data/dataset.csv and rerun."
        )

    df = pd.read_csv(DATA_PATH)
    if df.shape[1] < 2:
        raise ValueError("Dataset must have at least one feature column and one target column.")

    target_col = df.columns[-1]
    feature_cols = list(df.columns[:-1])
    df = df.dropna(subset=[target_col]).copy()

    X = df[feature_cols].copy()
    y_raw = df[target_col]
    task = detect_task(y_raw)

    cat_cols = [c for c in feature_cols if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c])]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    for col in num_cols:
        X[col] = X[col].astype(float)
    for col in cat_cols:
        X[col] = X[col].fillna("missing").astype(str)

    if task == "classification":
        y = LabelEncoder().fit_transform(y_raw.astype(str))
        stratify = y if pd.Series(y).value_counts().min() >= 2 else None
    else:
        y = y_raw.astype(float).to_numpy()
        stratify = None

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    MLRUNS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(TRACKING_URI)
    if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
        mlflow.create_experiment(EXPERIMENT_NAME, artifact_location=MLRUNS_DIR.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)

    best_run_id = None
    best_score = float("inf") if task == "regression" else float("-inf")
    primary_metric = "rmse" if task == "regression" else "f1"

    print(f"Task: {task} | Target: '{target_col}' | Features: {len(feature_cols)} "
          f"(numeric={len(num_cols)}, categorical={len(cat_cols)}) | Rows: {len(df)}")

    for i, params in enumerate(PARAM_GRID, start=1):
        preprocessor = ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ("num", "passthrough", num_cols),
            ],
            remainder="drop",
        )
        estimator = (
            XGBRegressor(random_state=42, **params)
            if task == "regression"
            else XGBClassifier(random_state=42, eval_metric="logloss", **params)
        )
        pipeline = Pipeline([("preprocess", preprocessor), ("model", estimator)])

        with mlflow.start_run(run_name=f"xgb_run_{i}") as run:
            pipeline.fit(X_train, y_train)
            preds = pipeline.predict(X_val)

            if task == "regression":
                metrics = {
                    "rmse": float(root_mean_squared_error(y_val, preds)),
                    "mae": float(mean_absolute_error(y_val, preds)),
                    "r2": float(r2_score(y_val, preds)),
                }
                score = metrics["rmse"]
                is_better = score < best_score
            else:
                metrics = {
                    "accuracy": float(accuracy_score(y_val, preds)),
                    "f1": float(f1_score(y_val, preds, average="weighted")),
                }
                score = metrics["f1"]
                is_better = score > best_score

            mlflow.log_params({**params, "task": task, "target": target_col})
            mlflow.log_metrics(metrics)
            trusted_cls = (
                "xgboost.sklearn.XGBRegressor"
                if task == "regression"
                else "xgboost.sklearn.XGBClassifier"
            )
            mlflow.sklearn.log_model(
                pipeline,
                name="model",
                input_example=X_train.head(5),
                skops_trusted_types=["xgboost.core.Booster", trusted_cls],
            )

            metric_str = ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"  [run {i}/{len(PARAM_GRID)}] {params} -> {metric_str} (id={run.info.run_id})")

            if is_better:
                best_score = score
                best_run_id = run.info.run_id

    best_uri = f"runs:/{best_run_id}/model"
    BEST_MODEL_FILE.write_text(best_uri + "\n", encoding="utf-8")
    print(f"\nBest run ({primary_metric}={best_score:.4f}): {best_uri}")
    print(f"Saved model URI to {BEST_MODEL_FILE}")


if __name__ == "__main__":
    main()
