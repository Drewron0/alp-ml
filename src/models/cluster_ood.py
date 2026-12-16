from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import DBSCAN_EPS
from src.features.insurance_features import InsuranceFeatureEngineer


class DensityOODClusterBundle:
    """Bundle encapsulating K-Means risk cohorts alongside standardized DBSCAN distance checks."""

    def __init__(
        self,
        cluster_pipe: Pipeline,
        scaled_reference: np.ndarray,
        cluster_cols: list[str],
        cluster_names: dict[int, str],
        eps: float = DBSCAN_EPS,
    ):
        self.cluster_pipe = cluster_pipe
        self.scaled_reference = np.asarray(scaled_reference, dtype=float)
        self.cluster_cols = list(cluster_cols)
        self.cluster_names = dict(cluster_names)
        self.eps = float(eps)

    def predict(self, X_eng: pd.DataFrame) -> np.ndarray:
        return self.cluster_pipe.predict(X_eng[self.cluster_cols])

    def assess_profile(self, df_raw: pd.DataFrame) -> dict[str, Any]:
        """Assign risk cohort and flag profiles exceeding DBSCAN density radius eps."""
        eng = InsuranceFeatureEngineer().fit_transform(df_raw)[self.cluster_cols]
        cluster_id = int(self.cluster_pipe.predict(eng)[0])
        scaled_vec = self.cluster_pipe.named_steps["scaler"].transform(eng)
        distances = np.linalg.norm(self.scaled_reference - scaled_vec[0], axis=1)
        min_dist = float(np.min(distances))
        is_outlier = bool(min_dist > self.eps)
        return {
            "id": cluster_id,
            "label": self.cluster_names.get(cluster_id, f"Cluster {cluster_id}"),
            "nearest_neighbor_distance": round(min_dist, 4),
            "dbscan_eps_limit": self.eps,
            "is_density_outlier": is_outlier,
        }
