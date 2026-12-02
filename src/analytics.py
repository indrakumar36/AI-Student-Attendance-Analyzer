"""Data analytics engine for KPIs, trends, and cohort comparisons."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from config import CATEGORY_ORDER, YEAR_LABELS


def compute_dashboard_kpis(
    summary_df: pd.DataFrame, attendance_df: pd.DataFrame
) -> Dict[str, Any]:
    """Calculate live KPIs strictly from current application data."""
    total_students = int(len(summary_df))
    total_records = int(len(attendance_df))

    if total_students == 0:
        return {
            "total_students": 0,
            "total_records": 0,
            "average_attendance": 0.0,
            "students_at_risk": 0,
            "students_critical": 0,
            "students_average": 0,
            "students_good": 0,
            "students_excellent": 0,
            "total_present": 0,
            "total_absent": 0,
            "overall_present_rate": 0.0,
            "category_distribution": pd.DataFrame(
                {"Category": CATEGORY_ORDER, "Count": [0, 0, 0, 0], "Percentage": [0.0, 0.0, 0.0, 0.0]}
            ),
        }

    avg_att = float(summary_df["attendance_percentage"].mean())
    counts = summary_df["attendance_category"].value_counts().to_dict()
    exc = int(counts.get("Excellent", 0))
    good = int(counts.get("Good", 0))
    avg_c = int(counts.get("Average", 0))
    crit = int(counts.get("Critical", 0))
    at_risk = avg_c + crit

    total_present = int((attendance_df["status"] == "Present").sum()) if not attendance_df.empty else 0
    total_absent = int((attendance_df["status"] == "Absent").sum()) if not attendance_df.empty else 0
    overall_rate = round((total_present / total_records) * 100.0, 2) if total_records > 0 else 0.0

    dist_rows = []
    for cat in CATEGORY_ORDER:
        cnt = int(counts.get(cat, 0))
        pct = round((cnt / total_students) * 100.0, 2) if total_students > 0 else 0.0
        dist_rows.append({"Category": cat, "Count": cnt, "Percentage": pct})

    return {
        "total_students": total_students,
        "total_records": total_records,
        "average_attendance": round(avg_att, 2),
        "students_at_risk": at_risk,
        "students_critical": crit,
        "students_average": avg_c,
        "students_good": good,
        "students_excellent": exc,
        "total_present": total_present,
        "total_absent": total_absent,
        "overall_present_rate": overall_rate,
        "category_distribution": pd.DataFrame(dist_rows),
    }


def compute_daily_trends(attendance_df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily attendance rate and 7-day rolling average."""
    if attendance_df.empty:
        return pd.DataFrame(
            columns=["date", "present", "absent", "total", "attendance_pct", "rolling_7d_pct"]
        )
    df = attendance_df.copy()
    df["is_present"] = (df["status"] == "Present").astype(int)
    daily = (
        df.groupby("date", as_index=False)
        .agg(present=("is_present", "sum"), total=("status", "count"))
        .sort_values("date")
    )
    daily["absent"] = daily["total"] - daily["present"]
    daily["attendance_pct"] = np.round((daily["present"] / daily["total"]) * 100.0, 2)
    daily["rolling_7d_pct"] = np.round(
        daily["attendance_pct"].rolling(window=7, min_periods=1).mean(), 2
    )
    daily["date_dt"] = pd.to_datetime(daily["date"])
    return daily


def compute_weekly_trends(attendance_df: pd.DataFrame) -> pd.DataFrame:
    """Compute weekly attendance aggregation with week-over-week delta."""
    if attendance_df.empty:
        return pd.DataFrame(
            columns=["week_start", "week_label", "present", "absent", "total", "attendance_pct", "wow_change_pct"]
        )
    df = attendance_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["is_present"] = (df["status"] == "Present").astype(int)
    df["week_start"] = df["date_dt"].dt.to_period("W").apply(lambda p: p.start_time.strftime("%Y-%m-%d"))

    weekly = (
        df.groupby("week_start", as_index=False)
        .agg(present=("is_present", "sum"), total=("status", "count"))
        .sort_values("week_start")
    )
    weekly["absent"] = weekly["total"] - weekly["present"]
    weekly["attendance_pct"] = np.round((weekly["present"] / weekly["total"]) * 100.0, 2)
    weekly["wow_change_pct"] = np.round(weekly["attendance_pct"].diff().fillna(0.0), 2)
    weekly["week_label"] = "Wk " + (np.arange(len(weekly)) + 1).astype(str) + " (" + weekly["week_start"] + ")"
    return weekly


def compute_monthly_trends(attendance_df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly attendance trends with month-over-month delta."""
    if attendance_df.empty:
        return pd.DataFrame(
            columns=["month", "month_label", "present", "absent", "total", "attendance_pct", "mom_change_pct"]
        )
    df = attendance_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["is_present"] = (df["status"] == "Present").astype(int)
    df["month"] = df["date_dt"].dt.strftime("%Y-%m")
    df["month_label"] = df["date_dt"].dt.strftime("%b %Y")

    monthly = (
        df.groupby(["month", "month_label"], as_index=False)
        .agg(present=("is_present", "sum"), total=("status", "count"))
        .sort_values("month")
    )
    monthly["absent"] = monthly["total"] - monthly["present"]
    monthly["attendance_pct"] = np.round((monthly["present"] / monthly["total"]) * 100.0, 2)
    monthly["mom_change_pct"] = np.round(monthly["attendance_pct"].diff().fillna(0.0), 2)
    return monthly


def compute_year_wise_stats(
    summary_df: pd.DataFrame, attendance_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute attendance and academic breakdown by academic year."""
    if summary_df.empty:
        return pd.DataFrame(
            columns=[
                "year", "year_label", "student_count", "avg_attendance_pct",
                "avg_cgpa", "at_risk_count", "present_records", "absent_records",
            ]
        )
    s_agg = (
        summary_df.groupby("year", as_index=False)
        .agg(
            student_count=("student_id", "count"),
            avg_attendance_pct=("attendance_percentage", "mean"),
            avg_cgpa=("cgpa", "mean"),
            at_risk_count=("is_at_risk", "sum"),
            present_records=("present_days", "sum"),
            absent_records=("absent_days", "sum"),
        )
        .sort_values("year")
    )
    s_agg["avg_attendance_pct"] = np.round(s_agg["avg_attendance_pct"], 2)
    s_agg["avg_cgpa"] = np.round(s_agg["avg_cgpa"], 2)
    s_agg["at_risk_count"] = s_agg["at_risk_count"].astype(int)
    s_agg["year_label"] = s_agg["year"].map(YEAR_LABELS).fillna(s_agg["year"].astype(str))
    return s_agg


def compute_day_of_week_stats(attendance_df: pd.DataFrame) -> pd.DataFrame:
    """Analyze attendance rate across weekdays."""
    if attendance_df.empty:
        return pd.DataFrame(columns=["day_num", "day_of_week", "present", "absent", "total", "attendance_pct"])
    df = attendance_df.copy()
    df["date_dt"] = pd.to_datetime(df["date"])
    df["day_num"] = df["date_dt"].dt.day_of_week
    df["day_of_week"] = df["date_dt"].dt.day_name()
    df["is_present"] = (df["status"] == "Present").astype(int)

    dow = (
        df.groupby(["day_num", "day_of_week"], as_index=False)
        .agg(present=("is_present", "sum"), total=("status", "count"))
        .sort_values("day_num")
    )
    dow["absent"] = dow["total"] - dow["present"]
    dow["attendance_pct"] = np.round((dow["present"] / dow["total"]) * 100.0, 2)
    return dow


def compute_growth_or_decline_summary(daily_df: pd.DataFrame) -> Dict[str, Any]:
    """Summarize attendance trajectory (growth vs decline) across the observed span."""
    if daily_df.empty or len(daily_df) < 2:
        return {
            "half_split_delta": 0.0,
            "recent_14d_delta": 0.0,
            "direction": "Insufficient Data",
            "peak_date": "-",
            "peak_pct": 0.0,
            "lowest_date": "-",
            "lowest_pct": 0.0,
        }

    mid = len(daily_df) // 2
    first_half = float(daily_df.iloc[:mid]["attendance_pct"].mean())
    second_half = float(daily_df.iloc[mid:]["attendance_pct"].mean())
    half_delta = round(second_half - first_half, 2)

    if len(daily_df) >= 28:
        recent_14 = float(daily_df.iloc[-14:]["attendance_pct"].mean())
        prior_14 = float(daily_df.iloc[-28:-14]["attendance_pct"].mean())
        recent_delta = round(recent_14 - prior_14, 2)
    else:
        recent_delta = half_delta

    if half_delta >= 1.0:
        direction = "Improving"
    elif half_delta <= -1.0:
        direction = "Declining"
    else:
        direction = "Stable"

    peak_row = daily_df.loc[daily_df["attendance_pct"].idxmax()]
    low_row = daily_df.loc[daily_df["attendance_pct"].idxmin()]

    return {
        "half_split_delta": half_delta,
        "recent_14d_delta": recent_delta,
        "direction": direction,
        "peak_date": str(peak_row["date"]),
        "peak_pct": float(peak_row["attendance_pct"]),
        "lowest_date": str(low_row["date"]),
        "lowest_pct": float(low_row["attendance_pct"]),
    }


def compute_factor_comparisons(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Compare average attendance across key student lifestyle & academic segments."""
    if summary_df.empty:
        return pd.DataFrame(columns=["Factor", "Segment", "Students", "Avg Attendance (%)", "At-Risk (%)"])

    rows = []
    for col, label in [
        ("hostel_status", "Hostel Status"),
        ("part_time_job", "Part-Time Job"),
        ("extracurricular_activities", "Extracurriculars"),
    ]:
        for val, grp in summary_df.groupby(col):
            rows.append(
                {
                    "Factor": label,
                    "Segment": f"{label}: {val}",
                    "Students": int(len(grp)),
                    "Avg Attendance (%)": round(float(grp["attendance_percentage"].mean()), 2),
                    "At-Risk (%)": round(float(grp["is_at_risk"].mean() * 100.0), 2),
                }
            )
    return pd.DataFrame(rows)
