"""AI Recommendation Engine generating personalized, data-driven interventions."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

import pandas as pd


def classes_needed_for_target(
    present_days: int, total_days: int, target_pct: float = 75.0
) -> Optional[int]:
    """Calculate consecutive present days required to reach target_pct."""
    if total_days <= 0:
        return None
    current_pct = (present_days / total_days) * 100.0
    if current_pct >= target_pct:
        return 0
    t = target_pct / 100.0
    if t >= 1.0:
        return None
    needed = (t * total_days - present_days) / (1.0 - t)
    return max(1, int(math.ceil(needed)))


def generate_student_recommendations(
    student_row: Dict[str, Any] | pd.Series,
    ml_risk_prob: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate personalized recommendations strictly grounded in student data."""
    att_pct = float(student_row.get("attendance_percentage", 0.0))
    present_days = int(student_row.get("present_days", 0))
    total_days = int(student_row.get("total_working_days", 0))
    trend_delta = float(student_row.get("attendance_trend_delta", 0.0))
    streak = int(student_row.get("max_absence_streak", 0))
    cgpa = float(student_row.get("cgpa", 0.0))
    distance = float(student_row.get("distance_from_campus", 0.0))
    hostel = str(student_row.get("hostel_status", "No")).strip()
    part_time = str(student_row.get("part_time_job", "No")).strip()
    extracurricular = str(student_row.get("extracurricular_activities", "No")).strip()

    recs: List[Dict[str, str]] = []

    # 1. Attendance Threshold Interventions
    if total_days == 0:
        recs.append(
            {
                "category": "Tracking",
                "severity": "Moderate",
                "title": "No Attendance Records Logged",
                "detail": "Begin recording daily attendance for this student to enable trend and risk tracking.",
            }
        )
    elif att_pct < 60.0:
        needed_75 = classes_needed_for_target(present_days, total_days, 75.0)
        recovery_note = (
            f" Needs {needed_75} consecutive present days to reach the 75% threshold."
            if needed_75
            else ""
        )
        recs.append(
            {
                "category": "Critical Attendance",
                "severity": "Urgent",
                "title": "Flag for Immediate Academic Intervention",
                "detail": (
                    f"Current attendance is critically low at {att_pct:.1f}% "
                    f"({present_days}/{total_days} days). Schedule mandatory faculty advisor "
                    f"counseling, notify guardians, and establish weekly check-ins.{recovery_note}"
                ),
            }
        )
    elif att_pct < 75.0:
        needed_75 = classes_needed_for_target(present_days, total_days, 75.0)
        recovery_note = (
            f" Attending the next {needed_75} consecutive working days will restore 75% compliance."
            if needed_75
            else ""
        )
        recs.append(
            {
                "category": "Attendance Recovery",
                "severity": "High",
                "title": "Implement Structured Attendance Recovery Plan",
                "detail": (
                    f"Attendance ({att_pct:.1f}%) is below the 75% institutional requirement."
                    f"{recovery_note} Monitor missed lectures and set bi-weekly targets."
                ),
            }
        )
    elif att_pct < 90.0:
        recs.append(
            {
                "category": "Attendance Maintenance",
                "severity": "Low",
                "title": "Maintain Consistent Attendance Trajectory",
                "detail": (
                    f"Good attendance standing at {att_pct:.1f}%. Maintain current routine to "
                    "push into the Excellent (>=90%) honor tier."
                ),
            }
        )
    else:
        recs.append(
            {
                "category": "Recognition",
                "severity": "Positive",
                "title": "Excellent Attendance Standing",
                "detail": (
                    f"Exemplary attendance at {att_pct:.1f}%. Eligible for academic consistency "
                    "recognition and peer mentoring roles."
                ),
            }
        )

    # 2. Recent Decline or ML Early Warning
    if trend_delta <= -6.0 or (ml_risk_prob is not None and ml_risk_prob >= 0.50 and att_pct >= 75.0):
        prob_txt = (
            f" ML model estimates a {ml_risk_prob * 100:.1f}% risk of future attendance dropping below 75%."
            if ml_risk_prob is not None
            else ""
        )
        recs.append(
            {
                "category": "Early Warning",
                "severity": "High",
                "title": "Address Recent Attendance Decline",
                "detail": (
                    f"Recent 14-day attendance shifted by {trend_delta:+.1f}% compared to earlier "
                    f"weeks.{prob_txt} Conduct a proactive check-in to identify emerging barriers."
                ),
            }
        )

    # 3. Consecutive Absence Streak
    if streak >= 4:
        recs.append(
            {
                "category": "Continuity",
                "severity": "High" if att_pct < 75.0 else "Moderate",
                "title": "Follow Up on Multi-Day Absence Streak",
                "detail": (
                    f"Recorded a maximum streak of {streak} consecutive absent days. Verify "
                    "medical or personal leave documentation and provide catch-up lecture notes."
                ),
            }
        )

    # 4. Academic Performance (CGPA)
    if cgpa < 6.0:
        recs.append(
            {
                "category": "Academic Support",
                "severity": "High",
                "title": "Assign Intensive Academic Tutoring",
                "detail": (
                    f"CGPA ({cgpa:.2f}) indicates academic vulnerability. Pair student with "
                    "departmental remedial workshops, peer tutoring, and structured exam prep."
                ),
            }
        )
    elif cgpa < 7.0:
        recs.append(
            {
                "category": "Academic Support",
                "severity": "Moderate",
                "title": "Recommend Faculty Office Hours & Study Groups",
                "detail": (
                    f"CGPA is {cgpa:.2f}. Regular attendance combined with weekly faculty office "
                    "hours can stabilize conceptual mastery."
                ),
            }
        )

    # 5. Commuting Distance
    if hostel == "No" and distance >= 15.0:
        recs.append(
            {
                "category": "Commute & Logistics",
                "severity": "Moderate" if att_pct < 80.0 else "Low",
                "title": "Optimize Commute & Transport Arrangements",
                "detail": (
                    f"Student commutes {distance:.1f} km daily (non-hostel). Suggest institutional "
                    "shuttle passes, peer carpooling, or priority consideration for campus hostel housing."
                ),
            }
        )

    # 6. Part-time Job Scheduling
    if part_time == "Yes" and (att_pct < 82.0 or cgpa < 7.2):
        recs.append(
            {
                "category": "Time Management",
                "severity": "High" if att_pct < 75.0 else "Moderate",
                "title": "Balance Part-Time Work & Class Schedule",
                "detail": (
                    "Part-time employment may be conflicting with lecture hours. Recommend "
                    "shifting work shifts to evenings/weekends and adopting a structured weekly planner."
                ),
            }
        )

    # 7. Extracurricular Balance
    if extracurricular == "Yes" and att_pct < 75.0:
        recs.append(
            {
                "category": "Schedule Balance",
                "severity": "Moderate",
                "title": "Prioritize Core Lectures Over Extracurriculars",
                "detail": (
                    "Temporarily reduce non-academic club/event hours until attendance rises "
                    "comfortably above the 75% threshold."
                ),
            }
        )

    # Determine overall priority and primary single-line action
    severities = [r["severity"] for r in recs]
    if "Urgent" in severities:
        priority = "Urgent"
    elif "High" in severities:
        priority = "High"
    elif "Moderate" in severities:
        priority = "Moderate"
    else:
        priority = "Low"

    primary_action = recs[0]["title"]
    if len(recs) > 1 and recs[0]["severity"] in ("Urgent", "High"):
        secondary = [r["title"] for r in recs[1:2]]
        if secondary:
            primary_action = f"{recs[0]['title']}; {secondary[0]}"

    return {
        "priority": priority,
        "primary_action": primary_action,
        "recommendations": recs,
    }
