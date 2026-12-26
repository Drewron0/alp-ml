from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from src.common.logging_config import configure_logging
from src.config import PATHS, get_mlflow_tracking_uri

configure_logging()
logger = logging.getLogger(__name__)


def configure_mlflow(tracking_uri_override: str | None = None) -> str:
    """Point MLflow tracking and registry to the configured SQLite MLOps backend."""
    PATHS.mlops_dir.mkdir(parents=True, exist_ok=True)
    PATHS.mlflow_artifacts_dir.mkdir(parents=True, exist_ok=True)
    tracking_uri = tracking_uri_override or get_mlflow_tracking_uri()
    mlflow.set_tracking_uri(tracking_uri)
    return tracking_uri


def _ensure_experiment(experiment_name: str, tracking_uri_override: str | None = None) -> None:
    configure_mlflow(tracking_uri_override)
    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        mlflow.create_experiment(experiment_name, artifact_location=PATHS.mlflow_artifacts_dir.as_uri())
    mlflow.set_experiment(experiment_name)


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
    tracking_uri_override: str | None = None,
) -> str:
    """Log parameters, metrics, tags, files, and sklearn-compatible model to MLflow."""
    _ensure_experiment(experiment_name, tracking_uri_override)
    clean_params = {k: (str(v) if v is None else v) for k, v in params.items()}
    clean_metrics = {k: float(v) for k, v in metrics.items()}

    with mlflow.start_run(run_name=run_name) as run:
        if tags:
            mlflow.set_tags(tags)
        mlflow.log_params(clean_params)
        mlflow.log_metrics(clean_metrics)
        if artifact_files:
            for artifact_path in artifact_files:
                if Path(artifact_path).exists():
                    mlflow.log_artifact(str(artifact_path))
        if model is not None:
            mlflow.sklearn.log_model(
                sk_model=model,
                name=model_artifact_path,
                serialization_format="cloudpickle",
                registered_model_name=registered_model_name,
            )
        return run.info.run_id


def log_parent_with_child_runs(
    experiment_name: str,
    parent_run_name: str,
    parent_params: dict[str, Any],
    parent_metrics: dict[str, float],
    child_runs: list[dict[str, Any]],
    tags: dict[str, str] | None = None,
    artifact_files: list[Path] | None = None,
    tracking_uri_override: str | None = None,
) -> str:
    """Log a parent model run together with nested hyperparameter or sweep child runs."""
    _ensure_experiment(experiment_name, tracking_uri_override)
    clean_parent_params = {k: (str(v) if v is None else v) for k, v in parent_params.items()}
    clean_parent_metrics = {k: float(v) for k, v in parent_metrics.items()}

    with mlflow.start_run(run_name=parent_run_name) as parent_run:
        if tags:
            mlflow.set_tags(tags)
        mlflow.log_params(clean_parent_params)
        mlflow.log_metrics(clean_parent_metrics)
        if artifact_files:
            for artifact_path in artifact_files:
                if Path(artifact_path).exists():
                    mlflow.log_artifact(str(artifact_path))

        for child in child_runs:
            c_name = str(child.get("run_name", "candidate"))
            c_params = {k: (str(v) if v is None else v) for k, v in dict(child.get("params", {})).items()}
            c_metrics = {k: float(v) for k, v in dict(child.get("metrics", {})).items()}
            with mlflow.start_run(run_name=c_name, nested=True):
                if child.get("tags"):
                    mlflow.set_tags(child["tags"])
                mlflow.log_params(c_params)
                mlflow.log_metrics(c_metrics)

        return parent_run.info.run_id


def get_mlops_summary(tracking_uri_override: str | None = None) -> dict[str, Any]:
    """Read MLflow experiments and registered models with graceful fallback on DB errors."""
    try:
        tracking_uri = configure_mlflow(tracking_uri_override)
        client = MlflowClient(tracking_uri=tracking_uri)
        experiments_out: list[dict[str, Any]] = []
        for exp in client.search_experiments():
            if exp.name == "Default":
                continue
            runs = client.search_runs(
                experiment_ids=[exp.experiment_id],
                order_by=["attributes.start_time DESC"],
                max_results=60,
            )
            run_items: list[dict[str, Any]] = []
            for r in runs:
                tags = {k: v for k, v in r.data.tags.items() if not k.startswith("mlflow.")}
                parent_id = r.data.tags.get("mlflow.parentRunId")
                run_items.append({
                    "run_id": r.info.run_id,
                    "parent_run_id": parent_id,
                    "run_name": r.info.run_name,
                    "status": r.info.status,
                    "metrics": {k: round(float(v), 4) for k, v in r.data.metrics.items()},
                    "params": dict(r.data.params),
                    "tags": tags,
                })
            experiments_out.append({
                "experiment_id": exp.experiment_id,
                "name": exp.name,
                "run_count": len(run_items),
                "runs": run_items,
            })

        registered_out: list[dict[str, Any]] = []
        for rm in client.search_registered_models():
            latest = rm.latest_versions[0] if rm.latest_versions else None
            registered_out.append({
                "name": rm.name,
                "latest_version": latest.version if latest else None,
                "run_id": latest.run_id if latest else None,
                "status": latest.status if latest else None,
            })

        return {
            "status": "ok",
            "tracking_uri": tracking_uri,
            "experiments": experiments_out,
            "registered_models": registered_out,
            "error": None,
        }
    except Exception as exc:
        logger.warning("MLflow summary unavailable (%s): %s", type(exc).__name__, exc)
        return {
            "status": "degraded",
            "tracking_uri": tracking_uri_override or get_mlflow_tracking_uri(),
            "experiments": [],
            "registered_models": [],
            "error": "MLflow store unavailable or degraded; model_card telemetry remains active.",
        }


def log_profile_comparison(result: dict[str, Any], model_card: dict[str, Any]) -> str:
    """Attach a hypothetical comparison to the evaluation run for the serving model."""
    client = MlflowClient(tracking_uri=get_mlflow_tracking_uri())
    parent = client.get_run(model_card["champion_run_id"])
    run = client.create_run(parent.info.experiment_id, run_name="Simulasi profil",
                            tags={"mlflow.parentRunId": parent.info.run_id, "model": result["model"]})
    run_id = run.info.run_id
    try:
        client.log_dict(run_id, result, "comparison.json")
        for key in ("cost_a", "cost_b", "delta_b_minus_a"):
            client.log_metric(run_id, key, result[key])
        client.set_terminated(run_id)
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    return run_id
