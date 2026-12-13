from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
import pandas as pd


@dataclass
class GateResult:
    name: str
    passed: bool
    detail: str


def check_generalization_gap(
    name: str,
    train_score: float,
    test_score: float,
    max_gap: float = 0.08,
    min_test_score: float | None = None,
) -> GateResult:
    """Verify model is neither severely overfitting nor underperforming."""
    gap = float(train_score - test_score)
    passed = abs(gap) <= max_gap and (min_test_score is None or test_score >= min_test_score)
    detail = f"train={train_score:.4f}, test={test_score:.4f}, gap={gap:+.4f} (limit={max_gap:.4f})"
    return GateResult(name=name, passed=passed, detail=detail)


def check_monotonic_pair(
    name: str,
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    low_df: pd.DataFrame,
    high_df: pd.DataFrame,
    min_delta: float = 0.0,
) -> GateResult:
    """Verify domain monotonicity: expected higher-risk/score profile exceeds baseline."""
    low_val = float(np.asarray(predict_fn(low_df)).ravel()[0])
    high_val = float(np.asarray(predict_fn(high_df)).ravel()[0])
    delta = high_val - low_val
    passed = delta > min_delta
    detail = f"low={low_val:.4f}, high={high_val:.4f}, delta={delta:+.4f}"
    return GateResult(name=name, passed=passed, detail=detail)


def check_no_nan_inf(
    name: str,
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    sample_df: pd.DataFrame,
) -> GateResult:
    """Verify predictions contain no NaNs or infinite values."""
    preds = np.asarray(predict_fn(sample_df), dtype=float)
    ok = bool(np.all(np.isfinite(preds)))
    return GateResult(
        name=name,
        passed=ok,
        detail=f"checked {len(preds)} predictions, finite={ok}",
    )


def regression_subgroup_audit(
    df_meta: pd.DataFrame,
    group_col: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> list[dict]:
    """Compute MAE, RMSE, and mean residual bias across demographic slices."""
    rows = []
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    for grp, idx in df_meta.groupby(group_col).groups.items():
        pos = df_meta.index.get_indexer(idx)
        yt = y_true_arr[pos]
        yp = y_pred_arr[pos]
        err = yp - yt
        rows.append({
            "group": str(grp),
            "count": int(len(yt)),
            "mae": round(float(np.mean(np.abs(err))), 3),
            "rmse": round(float(np.sqrt(np.mean(err ** 2))), 3),
            "mean_bias": round(float(np.mean(err)), 3),
        })
    return rows
