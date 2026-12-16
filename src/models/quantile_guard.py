from __future__ import annotations

import math
from dataclasses import dataclass

from src.config import EXTREME_OUTLIER_COST_FLOOR


@dataclass(frozen=True)
class BoundedInterval:
    point: float
    low: float
    high: float
    clamped_or_reordered: bool


def format_prediction_interval(
    q10_raw: float,
    point_raw: float,
    q90_raw: float,
    floor: float = EXTREME_OUTLIER_COST_FLOOR,
) -> BoundedInterval:
    """Enforce strictly finite, positive, ordered [low <= point <= high] bounds."""
    vals = (float(q10_raw), float(point_raw), float(q90_raw))
    if not all(math.isfinite(v) for v in vals):
        raise ValueError(f"Non-finite prediction outputs detected: {vals}")

    q10, point, q90 = vals
    lo_raw = min(q10, q90)
    hi_raw = max(q10, q90)
    bounded_point = max(floor, point)
    bounded_low = max(floor * 0.8, min(lo_raw, bounded_point))
    bounded_high = max(hi_raw, bounded_point)

    reordered = bool((q10 > q90) or (lo_raw > bounded_point) or (hi_raw < bounded_point) or (point < floor))
    return BoundedInterval(
        point=round(bounded_point, 2),
        low=round(bounded_low, 2),
        high=round(bounded_high, 2),
        clamped_or_reordered=reordered,
    )
