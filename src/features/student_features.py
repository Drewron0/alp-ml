from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


STUDENT_NUMERIC_COLS = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity",
]

STUDENT_ORDINAL_MAPS = {
    "Parental_Involvement": {"Low": 0, "Medium": 1, "High": 2},
    "Access_to_Resources": {"Low": 0, "Medium": 1, "High": 2},
    "Motivation_Level": {"Low": 0, "Medium": 1, "High": 2},
    "Family_Income": {"Low": 0, "Medium": 1, "High": 2},
    "Teacher_Quality": {"Low": 0, "Medium": 1, "High": 2},
    "Peer_Influence": {"Negative": 0, "Neutral": 1, "Positive": 2},
    "Parental_Education_Level": {"High School": 0, "College": 1, "Postgraduate": 2},
    "Distance_from_Home": {"Near": 0, "Moderate": 1, "Far": 2},
}

STUDENT_BINARY_MAPS = {
    "Extracurricular_Activities": {"No": 0, "Yes": 1},
    "Internet_Access": {"No": 0, "Yes": 1},
    "Learning_Disabilities": {"No": 0, "Yes": 1},
    "School_Type": {"Public": 0, "Private": 1},
    "Gender": {"Female": 0, "Male": 1},
}

STUDENT_RAW_FEATURES = (
    STUDENT_NUMERIC_COLS
    + list(STUDENT_ORDINAL_MAPS.keys())
    + list(STUDENT_BINARY_MAPS.keys())
)


class StudentFeatureEngineer(BaseEstimator, TransformerMixin):
    """Ordinal encoding + missing-safe SDG-4 educational equity feature engineering."""

    def __init__(self):
        self.num_medians_: dict[str, float] = {}
        self.cat_modes_: dict[str, str] = {}

    def fit(self, X: pd.DataFrame, y=None):
        df = X[STUDENT_RAW_FEATURES].copy()
        for col in STUDENT_NUMERIC_COLS:
            self.num_medians_[col] = float(pd.to_numeric(df[col], errors="coerce").median())
        for col in list(STUDENT_ORDINAL_MAPS.keys()) + list(STUDENT_BINARY_MAPS.keys()):
            mode_val = df[col].dropna().mode()
            self.cat_modes_[col] = str(mode_val.iloc[0]) if len(mode_val) else "Medium"
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X[STUDENT_RAW_FEATURES].copy()
        for col in STUDENT_NUMERIC_COLS:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(self.num_medians_[col])

        for col, mapping in STUDENT_ORDINAL_MAPS.items():
            clean = df[col].fillna(self.cat_modes_[col]).astype(str).str.strip()
            df[col] = clean.map(mapping).fillna(1.0).astype(float)

        for col, mapping in STUDENT_BINARY_MAPS.items():
            clean = df[col].fillna(self.cat_modes_[col]).astype(str).str.strip()
            df[col] = clean.map(mapping).fillna(0.0).astype(float)

        # Engineered domain interaction terms
        df["effective_study_load"] = df["Hours_Studied"] * (df["Attendance"] / 100.0)
        df["score_momentum"] = df["Previous_Scores"] * (df["Attendance"] / 100.0)
        df["support_index"] = (
            df["Parental_Involvement"]
            + df["Access_to_Resources"]
            + df["Internet_Access"]
            + df["Teacher_Quality"]
            + np.minimum(df["Tutoring_Sessions"], 4.0) * 0.5
        )
        df["equity_barrier_index"] = (
            (2.0 - df["Access_to_Resources"])
            + (2.0 - df["Family_Income"])
            + (1.0 - df["Internet_Access"])
            + df["Distance_from_Home"] * 0.5
            + df["Learning_Disabilities"] * 1.5
        )
        df["sleep_deviation"] = np.abs(df["Sleep_Hours"] - 7.5)
        df["academic_engagement"] = (
            df["Hours_Studied"] / 44.0
            + df["Attendance"] / 100.0
            + df["Motivation_Level"] / 2.0
        ) / 3.0
        return df


def compute_student_interventions(
    profile: dict,
    predict_score_fn,
    predict_risk_fn,
) -> list[dict]:
    """Simulate concrete SDG-4 school interventions and their predicted impact."""
    base_df = pd.DataFrame([profile])
    base_score = float(predict_score_fn(base_df)[0])
    base_risk = float(predict_risk_fn(base_df)[0])

    candidates = []
    att = float(profile["Attendance"])
    if att < 96:
        new_att = min(98, int(att + 12))
        candidates.append((
            "attendance_coaching",
            "Attendance Outreach & Commute Support",
            f"Attendance: {int(att)}% -> {new_att}%",
            dict(profile, Attendance=new_att),
        ))

    hrs = float(profile["Hours_Studied"])
    if hrs < 32:
        new_hrs = min(35, int(hrs + 6))
        candidates.append((
            "structured_study",
            "Guided Study Hall (+6 hrs/week)",
            f"Hours_Studied: {int(hrs)} -> {new_hrs}",
            dict(profile, Hours_Studied=new_hrs),
        ))

    tut = int(profile["Tutoring_Sessions"])
    if tut < 4:
        new_tut = min(5, tut + 2)
        candidates.append((
            "peer_tutoring",
            "Targeted Small-Group Tutoring (+2 sessions)",
            f"Tutoring_Sessions: {tut} -> {new_tut}",
            dict(profile, Tutoring_Sessions=new_tut),
        ))

    if profile.get("Access_to_Resources") != "High" or profile.get("Internet_Access") == "No":
        candidates.append((
            "resource_grant",
            "SDG 4.5 Digital & Learning Resource Grant",
            "Access_to_Resources -> High, Internet -> Yes",
            dict(profile, Access_to_Resources="High", Internet_Access="Yes"),
        ))

    # Holistic combined school support bundle
    combined = dict(
        profile,
        Attendance=min(98, max(int(att), int(att + 10))),
        Hours_Studied=min(34, max(int(hrs), int(hrs + 5))),
        Tutoring_Sessions=min(5, max(tut, tut + 2)),
        Access_to_Resources="High",
        Internet_Access="Yes",
    )
    candidates.append((
        "holistic_sdg4_plan",
        "Combined Multi-Factor SDG 4 Support Plan",
        "Attendance + Study + Tutoring + Full Resources",
        combined,
    ))

    results = []
    for cid, title, change, mod_prof in candidates:
        mdf = pd.DataFrame([mod_prof])
        new_score = float(predict_score_fn(mdf)[0])
        new_risk = float(predict_risk_fn(mdf)[0])
        results.append({
            "id": cid,
            "title": title,
            "change": change,
            "projected_score": round(new_score, 2),
            "score_gain": round(new_score - base_score, 2),
            "projected_risk_prob": round(new_risk, 4),
            "risk_reduction_pct": round((base_risk - new_risk) * 100.0, 1),
        })
    results.sort(key=lambda r: r["score_gain"], reverse=True)
    return results
