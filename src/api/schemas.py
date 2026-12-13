from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class InsuranceRequest(BaseModel):
    age: int = Field(34, ge=18, le=100)
    sex: Literal["male", "female"] = "female"
    bmi: float = Field(29.4, ge=12.0, le=65.0)
    children: int = Field(1, ge=0, le=12)
    smoker: Literal["yes", "no"] = "yes"
    region: Literal["northeast", "northwest", "southeast", "southwest"] = "southeast"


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
