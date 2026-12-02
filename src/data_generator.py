"""Reproducible synthetic dataset generator for AI Student Attendance Analyzer.

Clearly labeled as synthetic sample data for educational ML analytics demonstration.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Tuple

import numpy as np
import pandas as pd

from config import (
    ATTENDANCE_CSV,
    DEFAULT_NUM_DAYS,
    DEFAULT_NUM_STUDENTS,
    RANDOM_SEED,
    STUDENTS_CSV,
    ensure_directories,
)

FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Sai", "Reyansh", "Ayaan",
    "Krishna", "Ishaan", "Shaurya", "Atharv", "Kabir", "Rohan", "Pranav", "Siddharth",
    "Ananya", "Diya", "Saanvi", "Aadhya", "Kiara", "Myra", "Pari", "Anika",
    "Navya", "Ira", "Riya", "Meera", "Tanvi", "Kavya", "Shruti", "Neha",
    "Dev", "Karan", "Nikhil", "Rahul", "Varun", "Harsh", "Manish", "Gaurav",
    "Pooja", "Sneha", "Divya", "Priya", "Nandini", "Ritika", "Sakshi", "Aditi",
]

LAST_NAMES = [
    "Sharma", "Verma", "Patel", "Gupta", "Reddy", "Nair", "Iyer", "Menon",
    "Kulkarni", "Joshi", "Deshmukh", "Mehta", "Malhotra", "Kapoor", "Bhat", "Rao",
    "Singh", "Yadav", "Chauhan", "Mishra", "Pandey", "Tiwari", "Agarwal", "Banerjee",
    "Chatterjee", "Das", "Bose", "Sen", "Pillai", "Subramanian", "Krishnan", "Hegde",
]


def _generate_working_dates(num_days: int, end_date: date | None = None) -> list[date]:
    """Generate `num_days` weekday (Mon-Fri) working dates ending on or before `end_date`."""
    if end_date is None:
        end_date = date(2026, 11, 27)
    dates: list[date] = []
    cursor = end_date
    while len(dates) < num_days:
        if cursor.weekday() < 5:  # Monday=0 .. Friday=4
            dates.append(cursor)
        cursor -= timedelta(days=1)
    dates.reverse()
    return dates


def generate_sample_dataset(
    num_students: int = DEFAULT_NUM_STUDENTS,
    num_days: int = DEFAULT_NUM_DAYS,
    seed: int = RANDOM_SEED,
    save_csv: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a reproducible synthetic student & attendance dataset.

    Returns:
        (students_df, attendance_df)
    """
    ensure_directories()
    rng = np.random.default_rng(seed)

    # Tier archetypes so the cohort naturally covers Excellent, Good, Average, and Critical segments
    archetypes = rng.choice(
        ["excellent", "good", "average", "critical"],
        size=num_students,
        p=[0.26, 0.38, 0.22, 0.14],
    )

    student_records = []
    latent_base_probs = np.zeros(num_students)
    latent_trends = np.zeros(num_students)

    for idx in range(num_students):
        student_id = f"STU{idx + 1:04d}"
        first = FIRST_NAMES[int(rng.integers(0, len(FIRST_NAMES)))]
        last = LAST_NAMES[int(rng.integers(0, len(LAST_NAMES)))]
        student_name = f"{first} {last}"

        year = int(rng.choice([1, 2, 3, 4], p=[0.26, 0.25, 0.25, 0.24]))
        arch = archetypes[idx]

        # Lifestyle / academic attributes conditioned loosely on archetype + realistic noise
        if arch == "excellent":
            cgpa = float(np.clip(rng.normal(8.6, 0.65), 6.2, 9.95))
            hostel_prob = 0.55
            job_prob = 0.08
            extra_prob = 0.52
            base_prob = float(np.clip(rng.normal(0.94, 0.025), 0.88, 0.99))
            trend = float(rng.normal(0.005, 0.02))
        elif arch == "good":
            cgpa = float(np.clip(rng.normal(7.7, 0.75), 5.6, 9.5))
            hostel_prob = 0.45
            job_prob = 0.18
            extra_prob = 0.46
            base_prob = float(np.clip(rng.normal(0.83, 0.04), 0.73, 0.91))
            trend = float(rng.normal(0.0, 0.035))
        elif arch == "average":
            cgpa = float(np.clip(rng.normal(6.7, 0.80), 4.8, 8.7))
            hostel_prob = 0.30
            job_prob = 0.38 if year >= 3 else 0.22
            extra_prob = 0.38
            base_prob = float(np.clip(rng.normal(0.68, 0.045), 0.58, 0.78))
            trend = float(rng.normal(-0.02, 0.045))
        else:  # critical
            cgpa = float(np.clip(rng.normal(5.7, 0.85), 4.0, 7.9))
            hostel_prob = 0.20
            job_prob = 0.58 if year >= 2 else 0.35
            extra_prob = 0.25
            base_prob = float(np.clip(rng.normal(0.50, 0.065), 0.32, 0.63))
            trend = float(rng.normal(-0.04, 0.05))

        hostel_status = "Yes" if rng.random() < hostel_prob else "No"
        if hostel_status == "Yes":
            distance = float(np.round(rng.uniform(0.2, 1.8), 1))
        else:
            # Commuters in average/critical tiers tend to live slightly farther
            mean_dist = 9.0 if arch in ("excellent", "good") else 17.5
            distance = float(np.round(np.clip(rng.normal(mean_dist, 6.5), 1.5, 42.0), 1))

        part_time_job = "Yes" if rng.random() < job_prob else "No"
        extracurricular = "Yes" if rng.random() < extra_prob else "No"

        # Apply slight realistic penalties/boosts to attendance propensity
        adj_prob = base_prob
        if distance > 18.0:
            adj_prob -= 0.03
        if part_time_job == "Yes":
            adj_prob -= 0.03
        if hostel_status == "Yes":
            adj_prob += 0.015
        latent_base_probs[idx] = float(np.clip(adj_prob, 0.25, 0.99))
        latent_trends[idx] = trend

        student_records.append(
            {
                "student_id": student_id,
                "student_name": student_name,
                "year": year,
                "cgpa": round(cgpa, 2),
                "distance_from_campus": distance,
                "hostel_status": hostel_status,
                "part_time_job": part_time_job,
                "extracurricular_activities": extracurricular,
            }
        )

    students_df = pd.DataFrame(student_records)

    working_dates = _generate_working_dates(num_days)
    date_strings = [d.isoformat() for d in working_dates]
    day_of_week = np.array([d.weekday() for d in working_dates])

    # Day-of-week effect: Mondays and Fridays have slightly lower attendance
    dow_effect = np.where(day_of_week == 0, -0.025, np.where(day_of_week == 4, -0.035, 0.01))
    time_progress = np.linspace(-0.5, 0.5, num_days)

    # Build attendance matrix vectorized, adding mild autocorrelation (streaks)
    attendance_rows = []
    for idx, student_id in enumerate(students_df["student_id"]):
        p_base = latent_base_probs[idx]
        tr = latent_trends[idx]
        prev_absent = False
        for d_idx, d_str in enumerate(date_strings):
            p = p_base + tr * time_progress[d_idx] + dow_effect[d_idx]
            if prev_absent:
                p -= 0.06  # Multi-day illness / absence streak realism
            p = float(np.clip(p, 0.15, 0.995))
            is_present = bool(rng.random() < p)
            status = "Present" if is_present else "Absent"
            prev_absent = not is_present
            attendance_rows.append(
                {
                    "student_id": student_id,
                    "date": d_str,
                    "status": status,
                }
            )

    attendance_df = pd.DataFrame(attendance_rows)

    if save_csv:
        students_df.to_csv(STUDENTS_CSV, index=False)
        attendance_df.to_csv(ATTENDANCE_CSV, index=False)

    return students_df, attendance_df


if __name__ == "__main__":
    s_df, a_df = generate_sample_dataset()
    print(f"Generated {len(s_df)} students and {len(a_df)} attendance records.")
