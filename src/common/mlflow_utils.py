from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
from mlflow.tracking import MlflowClient


REPO_ROOT = Path(__file__).resolve().parents[2]
MLOPS_DIR = REPO_ROOT / "mlops"
MLFLOW_DB = MLOPS_DIR / "mlflow.db"
ARTIFACT_ROOT = MLOPS_DIR / "mlruns"


def configure_mlflow() -> str:
    """Point MLflow tracking and registry to the local SQLite MLOps store."""
    MLOPS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    tracking_uri = f"sqlite:///{MLFLOW_DB.as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)
    return tracking_uri


def log_experiment_run(
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
    model: Any = None,
    model_artifact_path: str = "model",
    registered_model_name: str | None = None,
    artifact_files: list[Path] | None = None,
) -> str:
    """Log parameters, metrics, tags, and optional sklearn-compatible model to MLflow."""
    configure_mlflow()
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        mlflow.create_experiment(experiment_name, artifact_location=ARTIFACT_ROOT.as_uri())
    mlflow.set_experiment(experiment_name)

    clean_params = {k: (str(v) if v is None else v) for k, v in params.items()}
    clean_metrics = {k: float(v) for k, v in metrics.items()}

    with mlflow.start_run(run_name=run_name) as run:
        if tags:
            mlflow.set_tags(tags)
        mlflow.log_params(clean_params)
        mlflow.log_metrics(clean_metrics)
        if artifact_files:
            for p in artifact_files:
                if Path(p).exists():
                    mlflow.log_artifact(str(p))
        if model is not None:
            mlflow.sklearn.log_model(
                sk_model=model,
                name=model_artifact_path,
                serialization_format="cloudpickle",
                registered_model_name=registered_model_name,
            )
        return run.info.run_id


def get_mlops_summary() -> dict[str, Any]:
    """Read experiments, latest runs, and registered models for the MLOps UI."""
    tracking_uri = configure_mlflow()
    client = MlflowClient(tracking_uri=tracking_uri)
    experiments_out = []
    for exp in client.search_experiments():
        if exp.name == "Default":
            continue
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["attributes.start_time DESC"],
            max_results=20,
        )
        run_items = []
        for r in runs:
            run_items.append({
                "run_id": r.info.run_id,
                "run_name": r.info.run_name,
                "status": r.info.status,
                "metrics": {k: round(float(v), 4) for k, v in r.data.metrics.items()},
                "params": r.data.params,
                "tags": {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")},
            })
        experiments_out.append({
            "experiment_id": exp.experiment_id,
            "name": exp.name,
            "run_count": len(run_items),
            "runs": run_items,
        })

    registered_out = []
    try:
        for rm in client.search_registered_models():
            latest = [
                {
                    "version": mv.version,
                    "run_id": mv.run_id,
                    "status": mv.status,
                    "creation_timestamp": mv.creation_timestamp,
                }
                for mv in (rm.latest_versions or [])
            ]
            registered_out.append({"name": rm.name, "versions": latest})
    except Exception:
        registered_out = []

    if not experiments_out:
        snapshot_path = MLOPS_DIR / "mlflow_snapshot.json"
        if snapshot_path.exists():
            return json.loads(snapshot_path.read_text(encoding="utf-8"))

    return {
        "tracking_uri": tracking_uri,
        "experiments": experiments_out,
        "registered_models": registered_out,
    }
