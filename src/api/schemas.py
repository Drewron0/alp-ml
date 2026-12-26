from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.config import (
    AGE_MAX,
    AGE_MIN,
    ALLOWED_REGION,
    ALLOWED_SEX,
    ALLOWED_SMOKER,
    BMI_MAX,
    BMI_MIN,
    CHILDREN_MAX,
    CHILDREN_MIN,
)


def _reject_bool_and_non_integer(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean value.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or not value.is_integer():
            raise ValueError(f"{field_name} must be a whole integer.")
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or "," in stripped:
            raise ValueError(f"{field_name} must be a plain integer.")
        try:
            num = float(stripped)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a valid integer.") from exc
        if not math.isfinite(num) or not num.is_integer():
            raise ValueError(f"{field_name} must be a whole integer.")
        return int(num)
    raise ValueError(f"{field_name} must be an integer.")


def _parse_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{field_name} cannot be a boolean value.")
    if isinstance(value, (int, float)):
        num = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped or "," in stripped:
            raise ValueError(f"{field_name} must use standard dot decimal notation.")
        try:
            num = float(stripped)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be numeric.") from exc
    else:
        raise ValueError(f"{field_name} must be numeric.")
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite (no NaN or Infinity).")
    return num


def _normalize_allowed_str(value: Any, allowed: tuple[str, ...], field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    norm = value.strip().lower()
    if norm not in allowed:
        raise ValueError(f"{field_name} must be one of {allowed}.")
    return norm


class InsuranceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: int = Field(34, ge=AGE_MIN, le=64)
    sex: Literal["female", "male"] = "female"
    bmi: float = Field(29.4, ge=16, le=53)
    children: int = Field(1, ge=CHILDREN_MIN, le=5)
    smoker: Literal["no", "yes"] = "yes"
    region: Literal["northeast", "northwest", "southeast", "southwest"] = "southeast"

    @field_validator("age", mode="before")
    @classmethod
    def check_age(cls, v: Any) -> int:
        return _reject_bool_and_non_integer(v, "age")

    @field_validator("children", mode="before")
    @classmethod
    def check_children(cls, v: Any) -> int:
        return _reject_bool_and_non_integer(v, "children")

    @field_validator("bmi", mode="before")
    @classmethod
    def check_bmi(cls, v: Any) -> float:
        return _parse_finite_float(v, "bmi")

    @field_validator("sex", mode="before")
    @classmethod
    def check_sex(cls, v: Any) -> str:
        return _normalize_allowed_str(v, ALLOWED_SEX, "sex")

    @field_validator("smoker", mode="before")
    @classmethod
    def check_smoker(cls, v: Any) -> str:
        return _normalize_allowed_str(v, ALLOWED_SMOKER, "smoker")

    @field_validator("region", mode="before")
    @classmethod
    def check_region(cls, v: Any) -> str:
        return _normalize_allowed_str(v, ALLOWED_REGION, "region")


class CompareProfilesRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile_a: InsuranceRequest
    profile_b: InsuranceRequest
    save_simulation: bool = False


class StudentRequest(BaseModel):
    Hours_Studied: int = Field(18, ge=1, le=60)
    Attendance: int = Field(82, ge=0, le=100)
    Parental_Involvement: Literal["Low", "Medium", "High"] = "Medium"
    Access_to_Resources: Literal["Low", "Medium", "High"] = "Low"
    Extracurricular_Activities: Literal["Yes", "No"] = "Yes"
    Sleep_Hours: int = Field(6, ge=3, le=12)
    Previous_Scores: int = Field(68, ge=0, le=100)
    Motivation_Level: Literal["Low", "Medium", "High"] = "Medium"
    Internet_Access: Literal["Yes", "No"] = "Yes"
    Tutoring_Sessions: int = Field(1, ge=0, le=10)
    Family_Income: Literal["Low", "Medium", "High"] = "Low"
    Teacher_Quality: Literal["Low", "Medium", "High"] = "Medium"
    School_Type: Literal["Public", "Private"] = "Public"
    Peer_Influence: Literal["Negative", "Neutral", "Positive"] = "Neutral"
    Physical_Activity: int = Field(3, ge=0, le=10)
    Learning_Disabilities: Literal["Yes", "No"] = "No"
    Parental_Education_Level: Literal["High School", "College", "Postgraduate"] = "High School"
    Distance_from_Home: Literal["Near", "Moderate", "Far"] = "Moderate"
    Gender: Literal["Female", "Male"] = "Female"


class PhishingRequest(BaseModel):
    url: str = Field(..., min_length=4, max_length=2048)
    fetch_live_dom: bool = True
