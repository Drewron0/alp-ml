from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "dataset.csv"
TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
BEST_MODEL_FILE = ROOT / "best_model.txt"
INDEX_PATH = ROOT / "index.html"

state: dict[str, Any] = {}


def detect_task(y: pd.Series) -> str:
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    unique_vals = y.dropna().unique()
    if len(unique_vals) <= 20 and all(float(v).is_integer() for v in unique_vals):
        return "classification"
    return "regression"


def load_schema() -> dict[str, Any]:
    df = pd.read_csv(DATA_PATH)
    target_col = df.columns[-1]
    feature_cols = list(df.columns[:-1])
    y_clean = df[target_col].dropna()
    task = detect_task(y_clean)

    features = []
    for col in feature_cols:
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            options = sorted(series.fillna("missing").astype(str).unique().tolist())
            features.append({"name": col, "type": "category", "options": options, "default": options[0]})
        else:
            median = series.dropna().median()
            default = round(float(median), 2) if pd.notna(median) else 0.0
            features.append({"name": col, "type": "number", "default": default})

    encoder = None
    if task == "classification":
        encoder = LabelEncoder().fit(y_clean.astype(str))

    return {
        "target": target_col,
        "task": task,
        "features": features,
        "encoder": encoder,
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not DATA_PATH.exists():
        raise RuntimeError(f"Dataset not found at {DATA_PATH}. Place your CSV there first.")
    if not BEST_MODEL_FILE.exists():
        raise RuntimeError(f"Model pointer not found at {BEST_MODEL_FILE}. Run `python train.py` first.")

    schema = load_schema()
    model_uri = BEST_MODEL_FILE.read_text(encoding="utf-8").strip()
    mlflow.set_tracking_uri(TRACKING_URI)

    state["schema"] = schema
    state["model"] = mlflow.pyfunc.load_model(model_uri)
    yield
    state.clear()


app = FastAPI(title="XGBoost + MLflow Predictor", lifespan=lifespan)


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(INDEX_PATH)


@app.get("/schema")
def get_schema() -> dict[str, Any]:
    schema = state["schema"]
    return {
        "target": schema["target"],
        "task": schema["task"],
        "features": schema["features"],
    }


@app.post("/predict")
def predict(payload: dict[str, Any]) -> dict[str, Any]:
    schema = state["schema"]
    row: dict[str, Any] = {}

    for feat in schema["features"]:
        name = feat["name"]
        if name not in payload:
            raise HTTPException(status_code=422, detail=f"Missing feature: '{name}'")
        raw_val = payload[name]
        if feat["type"] == "number":
            try:
                row[name] = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=f"Feature '{name}' must be a number.") from exc
        else:
            row[name] = str(raw_val)

    df = pd.DataFrame([row])
    pred = state["model"].predict(df)[0]

    if schema["task"] == "classification" and schema["encoder"] is not None:
        label = schema["encoder"].inverse_transform([int(pred)])[0]
        value = label.item() if hasattr(label, "item") else label
    else:
        value = round(float(pred), 2)

    return {"prediction": value}
