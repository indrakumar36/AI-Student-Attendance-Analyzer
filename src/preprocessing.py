"""Data preprocessing, feature engineering (leakage-free), and student summaries."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import AVERAGE_MIN, EXCELLENT_MIN, GOOD_MIN, OBSERVATION_RATIO

ML_FEATURE_COLUMNS: List[str] = [
    "year",
    "cgpa",
    "distance_from_campus",
    "hostel_status_bin",
    "part_time_job_bin",
    "extracurricular_bin",
    "hist_attendance_pct",
    "hist_present_days",
    "hist_absent_days",
    "hist_recent_14d_pct",
    "hist_trend",
    "hist_max_absence_streak",
]

FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "year": "Academic Year",
    "cgpa": "CGPA",
    "distance_from_campus": "Distance from Campus (km)",
    "hostel_status_bin": "Hostel Resident",
    "part_time_job_bin": "Part-Time Job",
    "extracurricular_bin": "Extracurricular Activities",
    "hist_attendance_pct": "Historical Attendance (%)",
    "hist_present_days": "Historical Present Days",
    "hist_absent_days": "Historical Absent Days",
    "hist_recent_14d_pct": "Recent 14-Day Attendance (%)",
    "hist_trend": "Attendance Trend Delta (%)",
    "hist_max_absence_streak": "Max Consecutive Absences",
}


def classify_attendance_category(pct: float) -> str:
    """Classify attendance percentage into standard institutional categories."""
    if pct >= EXCELLENT_MIN:
        return "Excellent"
    if pct >= GOOD_MIN:
        return "Good"
    if pct >= AVERAGE_MIN:
        return "Average"
    return "Critical"


def _max_absence_streak(statuses: List[str]) -> int:
    max_streak = 0
    current = 0
    for st in statuses:
        if st == "Absent":
            current += 1
            if current > max_streak:
                max_streak = current
        else:
            current = 0
    return max_streak


def _encode_binary(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1.0, "y": 1.0, "1": 1.0, "true": 1.0, "no": 0.0, "n": 0.0, "0": 0.0, "false": 0.0})
    )


def build_student_summary(
    students_df: pd.DataFrame, attendance_df: pd.DataFrame
) -> pd.DataFrame:
    """Aggregate attendance metrics per student using exact formula:
    Attendance Percentage = (Present Days / Total Working Days) * 100.
    """
    if students_df.empty:
        return pd.DataFrame(
            columns=list(students_df.columns)
            + [
                "present_days",
                "absent_days",
                "total_working_days",
                "attendance_percentage",
                "attendance_category",
                "is_at_risk",
                "recent_14d_pct",
                "attendance_trend_delta",
                "max_absence_streak",
            ]
        )

    students = students_df.copy()
    if attendance_df.empty:
        students["present_days"] = 0
        students["absent_days"] = 0
        students["total_working_days"] = 0
        students["attendance_percentage"] = 0.0
        students["attendance_category"] = "Critical"
        students["is_at_risk"] = True
        students["recent_14d_pct"] = 0.0
        students["attendance_trend_delta"] = 0.0
        students["max_absence_streak"] = 0
        return students

    att = attendance_df.copy()
    att["is_present"] = (att["status"] == "Present").astype(int)
    att = att.sort_values(["student_id", "date"])

    agg = (
        att.groupby("student_id", as_index=False)
        .agg(
            present_days=("is_present", "sum"),
            total_working_days=("status", "count"),
        )
    )
    agg["absent_days"] = agg["total_working_days"] - agg["present_days"]
    agg["attendance_percentage"] = np.where(
        agg["total_working_days"] > 0,
        np.round((agg["present_days"] / agg["total_working_days"]) * 100.0, 2),
        0.0,
    )

    # Recent 14-day vs prior trend and max absence streak per student
    trend_rows = []
    for sid, grp in att.groupby("student_id", sort=False):
        statuses = grp["status"].tolist()
        is_p = grp["is_present"].to_numpy()
        if len(is_p) >= 14:
            recent_pct = float(is_p[-14:].mean() * 100.0)
            prior_pct = float(is_p[:-14].mean() * 100.0) if len(is_p) > 14 else recent_pct
        else:
            recent_pct = float(is_p.mean() * 100.0)
            prior_pct = recent_pct
        trend_rows.append(
            {
                "student_id": sid,
                "recent_14d_pct": round(recent_pct, 2),
                "attendance_trend_delta": round(recent_pct - prior_pct, 2),
                "max_absence_streak": _max_absence_streak(statuses),
            }
        )
    trend_df = pd.DataFrame(trend_rows)

    merged = students.merge(agg, on="student_id", how="left").merge(
        trend_df, on="student_id", how="left"
    )
    merged["present_days"] = merged["present_days"].fillna(0).astype(int)
    merged["absent_days"] = merged["absent_days"].fillna(0).astype(int)
    merged["total_working_days"] = merged["total_working_days"].fillna(0).astype(int)
    merged["attendance_percentage"] = merged["attendance_percentage"].fillna(0.0).astype(float)
    merged["recent_14d_pct"] = merged["recent_14d_pct"].fillna(0.0).astype(float)
    merged["attendance_trend_delta"] = merged["attendance_trend_delta"].fillna(0.0).astype(float)
    merged["max_absence_streak"] = merged["max_absence_streak"].fillna(0).astype(int)

    merged["attendance_category"] = merged["attendance_percentage"].apply(
        classify_attendance_category
    )
    merged["is_at_risk"] = merged["attendance_percentage"] < GOOD_MIN
    return merged


def _compute_historical_features(
    students_df: pd.DataFrame, obs_att_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute ML features strictly from the observation window (no future data)."""
    df = students_df.copy()
    df["hostel_status_bin"] = _encode_binary(df["hostel_status"])
    df["part_time_job_bin"] = _encode_binary(df["part_time_job"])
    df["extracurricular_bin"] = _encode_binary(df["extracurricular_activities"])
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df["cgpa"] = pd.to_numeric(df["cgpa"], errors="coerce")
    df["distance_from_campus"] = pd.to_numeric(df["distance_from_campus"], errors="coerce")

    if obs_att_df.empty:
        for col in [
            "hist_attendance_pct",
            "hist_present_days",
            "hist_absent_days",
            "hist_recent_14d_pct",
            "hist_trend",
            "hist_max_absence_streak",
        ]:
            df[col] = np.nan
        return df

    att = obs_att_df.sort_values(["student_id", "date"]).copy()
    att["is_present"] = (att["status"] == "Present").astype(int)

    hist_rows = []
    for sid, grp in att.groupby("student_id", sort=False):
        statuses = grp["status"].tolist()
        is_p = grp["is_present"].to_numpy()
        total_d = len(is_p)
        present_d = int(is_p.sum())
        absent_d = int(total_d - present_d)
        hist_pct = float((present_d / total_d) * 100.0) if total_d > 0 else np.nan
        if total_d >= 14:
            recent_pct = float(is_p[-14:].mean() * 100.0)
            early_pct = float(is_p[:-14].mean() * 100.0) if total_d > 14 else recent_pct
        else:
            recent_pct = hist_pct
            early_pct = hist_pct
        hist_rows.append(
            {
                "student_id": sid,
                "hist_attendance_pct": round(hist_pct, 2),
                "hist_present_days": present_d,
                "hist_absent_days": absent_d,
                "hist_recent_14d_pct": round(recent_pct, 2),
                "hist_trend": round(recent_pct - early_pct, 2),
                "hist_max_absence_streak": _max_absence_streak(statuses),
            }
        )

    hist_df = pd.DataFrame(hist_rows)
    return df.merge(hist_df, on="student_id", how="left")


def prepare_temporal_ml_dataset(
    students_df: pd.DataFrame,
    attendance_df: pd.DataFrame,
    observation_ratio: float = OBSERVATION_RATIO,
) -> Tuple[pd.DataFrame, Dict[str, str | int]]:
    """Create leakage-free training dataset by splitting attendance chronologically.

    - Observation window (first ~67% of dates): used to compute historical features.
    - Future prediction window (remaining ~33% of dates): used ONLY to build target labels.
    """
    if students_df.empty or attendance_df.empty:
        raise ValueError("Students and attendance records are required to prepare ML dataset.")

    unique_dates = sorted(attendance_df["date"].astype(str).unique().tolist())
    if len(unique_dates) < 12:
        raise ValueError(
            f"At least 12 distinct attendance dates are required for temporal splitting (found {len(unique_dates)})."
        )

    cutoff_idx = max(6, min(len(unique_dates) - 4, int(len(unique_dates) * observation_ratio)))
    obs_dates = set(unique_dates[:cutoff_idx])
    fut_dates = set(unique_dates[cutoff_idx:])

    obs_att = attendance_df[attendance_df["date"].isin(obs_dates)].copy()
    fut_att = attendance_df[attendance_df["date"].isin(fut_dates)].copy()

    features_df = _compute_historical_features(students_df, obs_att)

    fut_att["is_present"] = (fut_att["status"] == "Present").astype(int)
    fut_agg = (
        fut_att.groupby("student_id", as_index=False)
        .agg(fut_present=("is_present", "sum"), fut_total=("status", "count"))
    )
    fut_agg = fut_agg[fut_agg["fut_total"] > 0].copy()
    fut_agg["future_attendance_pct"] = np.round(
        (fut_agg["fut_present"] / fut_agg["fut_total"]) * 100.0, 2
    )
    fut_agg["target_category"] = fut_agg["future_attendance_pct"].apply(
        classify_attendance_category
    )
    fut_agg["target_at_risk"] = (fut_agg["future_attendance_pct"] < GOOD_MIN).astype(int)

    dataset = features_df.merge(
        fut_agg[["student_id", "future_attendance_pct", "target_category", "target_at_risk"]],
        on="student_id",
        how="inner",
    )

    split_meta: Dict[str, str | int] = {
        "total_dates": len(unique_dates),
        "observation_days": len(obs_dates),
        "prediction_days": len(fut_dates),
        "obs_start": unique_dates[0],
        "obs_end": unique_dates[cutoff_idx - 1],
        "pred_start": unique_dates[cutoff_idx],
        "pred_end": unique_dates[-1],
        "num_samples": len(dataset),
    }
    return dataset, split_meta


def build_inference_features(
    students_df: pd.DataFrame,
    attendance_df: pd.DataFrame,
    lookback_days: Optional[int] = 60,
) -> pd.DataFrame:
    """Build live inference features for current students from their recent attendance history."""
    if students_df.empty:
        return pd.DataFrame()
    if attendance_df.empty or lookback_days is None:
        return _compute_historical_features(students_df, attendance_df)

    unique_dates = sorted(attendance_df["date"].astype(str).unique().tolist())
    recent_dates = set(unique_dates[-lookback_days:])
    recent_att = attendance_df[attendance_df["date"].isin(recent_dates)].copy()
    return _compute_historical_features(students_df, recent_att)
