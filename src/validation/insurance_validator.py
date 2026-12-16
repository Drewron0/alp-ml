from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    AGE_MAX,
    AGE_MIN,
    ALLOWED_REGION,
    ALLOWED_SEX,
    ALLOWED_SMOKER,
    BMI_MAX,
    BMI_MIN,
    CHARGE_QUARTILE_BINS,
    CHARGES_MIN_EXCLUSIVE,
    CHILDREN_MAX,
    CHILDREN_MIN,
    INSURANCE_RAW_COLUMNS,
    INSURANCE_TARGET_COLUMN,
    INSURANCE_TRAINING_COLUMNS,
    MIN_TRAINING_ROWS,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ValidationIssue:
    field: str
    row_index: int | None
    code: str
    message: str


@dataclass
class ValidationReport:
    passed: bool
    mode: str
    raw_rows: int
    valid_rows: int
    duplicate_rows_removed: int = 0
    duplicate_indices: list[int] = field(default_factory=list)
    issues: list[ValidationIssue] = field(default_factory=list)
    data_sha256: str = ""
    timestamp_utc: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "mode": self.mode,
            "raw_rows": self.raw_rows,
            "valid_rows": self.valid_rows,
            "duplicate_rows_removed": self.duplicate_rows_removed,
            "duplicate_indices": list(self.duplicate_indices),
            "issues": [asdict(item) for item in self.issues],
            "data_sha256": self.data_sha256,
            "timestamp_utc": self.timestamp_utc,
        }


class DataValidationError(ValueError):
    """Raised when input tabular data violates schema, type, or domain bounds."""

    def __init__(self, report: ValidationReport):
        self.report = report
        summary = "; ".join(f"[{iss.code}] {iss.field}: {iss.message}" for iss in report.issues[:5])
        super().__init__(f"Data validation failed ({report.mode}): {summary}")


# Parsing helpers with explicit bool and locale guards

def _parse_numeric_value(val: Any, col: str, row_idx: int, integer_only: bool) -> float | int | ValidationIssue:
    if isinstance(val, (bool, np.bool_)):
        return ValidationIssue(col, row_idx, "BOOLEAN_NOT_ALLOWED", "Boolean value is invalid for numeric field.")
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return ValidationIssue(col, row_idx, "MISSING_OR_NON_FINITE", "Value must be finite and non-null.")
    if isinstance(val, (np.floating, np.integer)):
        num = float(val)
    elif isinstance(val, (int, float)):
        num = float(val)
    elif isinstance(val, str):
        stripped = val.strip()
        if not stripped or "," in stripped:
            return ValidationIssue(col, row_idx, "MALFORMED_NUMERIC_STRING", "Malformed or locale-comma numeric string.")
        try:
            num = float(stripped)
        except ValueError:
            return ValidationIssue(col, row_idx, "UNPARSEABLE_NUMBER", "String could not be parsed as float.")
    else:
        return ValidationIssue(col, row_idx, "INVALID_TYPE", f"Unsupported type {type(val).__name__}.")

    if not math.isfinite(num):
        return ValidationIssue(col, row_idx, "NON_FINITE_NUMBER", "Value must be finite (no NaN or Inf).")
    if integer_only:
        if not num.is_integer():
            return ValidationIssue(col, row_idx, "NON_INTEGER_VALUE", f"Expected whole integer, got {num}.")
        return int(num)
    return float(num)


def _normalize_category(val: Any, col: str, row_idx: int, allowed: tuple[str, ...]) -> str | ValidationIssue:
    if isinstance(val, (bool, np.bool_)) or val is None or (isinstance(val, float) and not math.isfinite(val)):
        return ValidationIssue(col, row_idx, "INVALID_CATEGORY_VALUE", "Category must be a non-empty string.")
    if not isinstance(val, str):
        return ValidationIssue(col, row_idx, "INVALID_CATEGORY_TYPE", f"Expected string category, got {type(val).__name__}.")
    norm = val.strip().lower()
    if norm not in allowed:
        return ValidationIssue(col, row_idx, "UNEXPECTED_CATEGORY", f"Value '{val}' not in allowed set {allowed}.")
    return norm


def _compute_dataframe_sha256(df: pd.DataFrame) -> str:
    payload = df.to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# Public validation entrypoints

def _validate_core(
    df: pd.DataFrame,
    mode: str,
    required_columns: list[str] | tuple[str, ...],
    deduplicate: bool,
    allow_extra_columns: bool,
) -> tuple[pd.DataFrame, ValidationReport]:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    raw_rows = int(len(df))
    issues: list[ValidationIssue] = []

    if raw_rows == 0:
        issues.append(ValidationIssue("dataset", None, "EMPTY_DATASET", "Dataset contains zero rows."))
        report = ValidationReport(False, mode, raw_rows, 0, issues=issues)
        raise DataValidationError(report)

    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        issues.append(ValidationIssue("schema", None, "MISSING_COLUMNS", f"Missing columns: {missing_cols}."))

    if not allow_extra_columns:
        extra_cols = [str(c) for c in df.columns if str(c) not in required_columns]
        if extra_cols:
            issues.append(ValidationIssue("schema", None, "UNEXPECTED_COLUMNS", f"Unexpected columns: {extra_cols}."))

    if issues:
        report = ValidationReport(False, mode, raw_rows, 0, issues=issues)
        raise DataValidationError(report)

    work = df[list(required_columns)].copy().reset_index(drop=True)
    numeric_specs: dict[str, tuple[bool, float, float, bool]] = {
        "age": (True, float(AGE_MIN), float(AGE_MAX), True),
        "bmi": (False, BMI_MIN, BMI_MAX, True),
        "children": (True, float(CHILDREN_MIN), float(CHILDREN_MAX), True),
    }
    if INSURANCE_TARGET_COLUMN in required_columns:
        numeric_specs[INSURANCE_TARGET_COLUMN] = (False, CHARGES_MIN_EXCLUSIVE, math.inf, False)

    category_specs: dict[str, tuple[str, ...]] = {
        "sex": ALLOWED_SEX,
        "smoker": ALLOWED_SMOKER,
        "region": ALLOWED_REGION,
    }

    parsed_cols: dict[str, list[Any]] = {col: [] for col in required_columns}

    for row_idx in range(len(work)):
        for col, (is_int, lo, hi, inclusive_lo) in numeric_specs.items():
            raw_val = work[col].iloc[row_idx]
            parsed = _parse_numeric_value(raw_val, col, row_idx, integer_only=is_int)
            if isinstance(parsed, ValidationIssue):
                issues.append(parsed)
                continue
            below_min = parsed < lo if inclusive_lo else parsed <= lo
            if below_min or parsed > hi:
                issues.append(
                    ValidationIssue(col, row_idx, "OUT_OF_RANGE", f"Value {parsed} outside allowed domain [{lo}, {hi}].")
                )
                continue
            parsed_cols[col].append(parsed)

        for col, allowed in category_specs.items():
            raw_val = work[col].iloc[row_idx]
            norm = _normalize_category(raw_val, col, row_idx, allowed)
            if isinstance(norm, ValidationIssue):
                issues.append(norm)
                continue
            parsed_cols[col].append(norm)

        if len(issues) >= 25:
            break

    if issues:
        report = ValidationReport(False, mode, raw_rows, 0, issues=issues)
        raise DataValidationError(report)

    clean_df = pd.DataFrame(parsed_cols)[list(required_columns)]
    dup_indices: list[int] = []
    if deduplicate:
        dup_mask = clean_df.duplicated(keep="first")
        dup_indices = [int(i) for i in clean_df.index[dup_mask].tolist()]
        if dup_indices:
            clean_df = clean_df.loc[~dup_mask].reset_index(drop=True)
            logger.info("Removed %d exact duplicate row(s) during %s validation: %s", len(dup_indices), mode, dup_indices)

    if mode == "training":
        if len(clean_df) < MIN_TRAINING_ROWS:
            issues.append(
                ValidationIssue(
                    "dataset",
                    None,
                    "INSUFFICIENT_ROWS",
                    f"Training requires at least {MIN_TRAINING_ROWS} unique rows, got {len(clean_df)}.",
                )
            )
        elif clean_df[INSURANCE_TARGET_COLUMN].nunique() < CHARGE_QUARTILE_BINS:
            issues.append(
                ValidationIssue(
                    INSURANCE_TARGET_COLUMN,
                    None,
                    "DEGENERATE_TARGET",
                    "Target variable lacks variance required for quartile stratification.",
                )
            )
        if issues:
            report = ValidationReport(False, mode, raw_rows, len(clean_df), len(dup_indices), dup_indices, issues=issues)
            raise DataValidationError(report)

    checksum = _compute_dataframe_sha256(clean_df)
    report = ValidationReport(
        passed=True,
        mode=mode,
        raw_rows=raw_rows,
        valid_rows=int(len(clean_df)),
        duplicate_rows_removed=len(dup_indices),
        duplicate_indices=dup_indices,
        issues=[],
        data_sha256=checksum,
    )
    return clean_df, report


def validate_training_dataframe(
    df: pd.DataFrame,
    allow_extra_columns: bool = False,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate and deduplicate training data before any split or fitting step."""
    return _validate_core(
        df=df,
        mode="training",
        required_columns=INSURANCE_TRAINING_COLUMNS,
        deduplicate=True,
        allow_extra_columns=allow_extra_columns,
    )


def validate_inference_dataframe(
    df: pd.DataFrame,
    allow_extra_columns: bool = False,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate incoming inference rows strictly without silent clipping."""
    return _validate_core(
        df=df,
        mode="inference",
        required_columns=INSURANCE_RAW_COLUMNS,
        deduplicate=False,
        allow_extra_columns=allow_extra_columns,
    )
