"""Automated student attendance risk assessment module."""

from __future__ import annotations

from typing import Optional

import pandas as pd

from config import AVERAGE_MIN, EXCELLENT_MIN, GOOD_MIN
from src.recommendation import generate_student_recommendations


def map_risk_level(pct: float) -> str:
    """Map attendance percentage to explicit risk level."""
    if pct >= EXCELLENT_MIN:
        return "Minimal Risk"
    if pct >= GOOD_MIN:
        return "Low Risk"
    if pct >= AVERAGE_MIN:
        return "Moderate Risk"
    return "Critical Risk"


def assess_student_risks(
    summary_df: pd.DataFrame,
    ml_predictions_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Classify all students by attendance risk and attach personalized actions."""
    if summary_df.empty:
        return summary_df.copy()

    df = summary_df.copy()
    if ml_predictions_df is not None and not ml_predictions_df.empty:
        cols = [
            c
            for c in [
                "student_id",
                "predicted_category",
                "risk_probability",
                "ml_risk_label",
            ]
            if c in ml_predictions_df.columns
        ]
        df = df.merge(ml_predictions_df[cols], on="student_id", how="left")
    else:
        df["predicted_category"] = None
        df["risk_probability"] = None
        df["ml_risk_label"] = None

    df["risk_category"] = df["attendance_category"]
    df["risk_level"] = df["attendance_percentage"].apply(map_risk_level)

    actions = []
    priorities = []
    for _, row in df.iterrows():
        prob = row.get("risk_probability")
        prob_val = float(prob) if pd.notna(prob) else None
        rec = generate_student_recommendations(row, ml_risk_prob=prob_val)
        actions.append(rec["primary_action"])
        priorities.append(rec["priority"])

    df["recommended_action"] = actions
    df["intervention_priority"] = priorities
    return df
