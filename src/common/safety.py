from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable
import math

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


def check_generalization_gap(
    name: str,
    train_score: float,
    test_score: float,
    max_gap: float = 0.06,
    min_test_score: float | None = None,
) -> GateResult:
    """Verify model is neither severely overfitting nor underperforming."""
    if not (math.isfinite(train_score) and math.isfinite(test_score)):
        return GateResult(name=name, passed=False, detail="Non-finite R2 score detected.")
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
    """Verify domain monotonicity: expected higher-risk profile exceeds baseline by min_delta."""
    low_val = float(np.asarray(predict_fn(low_df), dtype=float).ravel()[0])
    high_val = float(np.asarray(predict_fn(high_df), dtype=float).ravel()[0])
    if not (math.isfinite(low_val) and math.isfinite(high_val)):
        return GateResult(name=name, passed=False, detail="Non-finite monotonic check prediction.")
    delta = high_val - low_val
    passed = delta >= min_delta
    detail = f"low={low_val:.4f}, high={high_val:.4f}, delta={delta:+.4f} (min={min_delta:.1f})"
    return GateResult(name=name, passed=passed, detail=detail)


def check_no_nan_inf(
    name: str,
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    sample_df: pd.DataFrame,
) -> GateResult:
    """Verify predictions contain only finite numbers."""
    preds = np.asarray(predict_fn(sample_df), dtype=float)
    ok = bool(preds.size > 0 and np.all(np.isfinite(preds)))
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
) -> list[dict[str, Any]]:
    """Compute finite MAE, RMSE, mean bias, and max absolute error across subgroup slices."""
    rows: list[dict[str, Any]] = []
    if df_meta.empty or group_col not in df_meta.columns:
        return rows
    y_true_arr = np.asarray(y_true, dtype=float)
    y_pred_arr = np.asarray(y_pred, dtype=float)
    meta_reset = df_meta.reset_index(drop=True)
    for grp, idx in meta_reset.groupby(group_col).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        if pos.size == 0:
            continue
        yt = y_true_arr[pos]
        yp = y_pred_arr[pos]
        err = yp - yt
        abs_err = np.abs(err)
        mae = float(np.mean(abs_err))
        rmse = float(np.sqrt(np.mean(err ** 2)))
        bias = float(np.mean(err))
        max_abs = float(np.max(abs_err))
        rows.append({
            "group": str(grp),
            "count": int(pos.size),
            "mae": round(mae if math.isfinite(mae) else 0.0, 3),
            "rmse": round(rmse if math.isfinite(rmse) else 0.0, 3),
            "mean_bias": round(bias if math.isfinite(bias) else 0.0, 3),
            "max_abs_err": round(max_abs if math.isfinite(max_abs) else 0.0, 3),
        })
    return rows
