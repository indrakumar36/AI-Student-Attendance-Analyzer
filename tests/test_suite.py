"""Comprehensive end-to-end test suite for AI Student Attendance Analyzer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from config import ATTENDANCE_CSV, DB_PATH, MODEL_PATH, STUDENTS_CSV
from src.analytics import (
    compute_daily_trends,
    compute_dashboard_kpis,
    compute_day_of_week_stats,
    compute_factor_comparisons,
    compute_growth_or_decline_summary,
    compute_monthly_trends,
    compute_weekly_trends,
    compute_year_wise_stats,
)
from src.attendance_manager import AttendanceManager
from src.model_training import train_and_evaluate_model
from src.prediction import ensure_model_trained, predict_for_students, predict_single_scenario
from src.preprocessing import build_student_summary, prepare_temporal_ml_dataset
from src.recommendation import generate_student_recommendations
from src.report_generator import (
    generate_at_risk_csv,
    generate_at_risk_pdf,
    generate_individual_csv,
    generate_individual_pdf,
    generate_ml_eval_csv,
    generate_ml_eval_pdf,
    generate_monthly_csv,
    generate_monthly_pdf,
    generate_overall_csv,
    generate_overall_pdf,
)
from src.risk_assessment import assess_student_risks


class TestAttendanceAnalyzer(unittest.TestCase):
    def test_01_sample_dataset_and_persistence(self) -> None:
        mgr = AttendanceManager(DB_PATH)
        mgr.initialize_database(auto_seed=True)
        students = mgr.get_all_students()
        attendance = mgr.get_all_attendance()
        self.assertGreaterEqual(len(students), 300)
        self.assertEqual(students["student_id"].nunique(), len(students))
        self.assertGreaterEqual(attendance["date"].nunique(), 90)
        self.assertTrue(STUDENTS_CSV.exists())
        self.assertTrue(ATTENDANCE_CSV.exists())

    def test_02_crud_duplicate_prevention_and_restart_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_db = Path(tmpdir) / "test.db"
            mgr = AttendanceManager(tmp_db)

            # Add student
            ok, _ = mgr.add_student("TST001", "Test Student", 2, 8.1, 4.5, "Yes", "No", "Yes", sync_csv=False)
            self.assertTrue(ok)

            # Duplicate Student ID prevented
            ok_dup, msg_dup = mgr.add_student("TST001", "Dup Student", 2, 7.0, 5.0, "No", "No", "No", sync_csv=False)
            self.assertFalse(ok_dup)
            self.assertIn("Duplicate", msg_dup)

            # Invalid input prevented
            ok_bad, _ = mgr.add_student("TST002", "Bad CGPA", 5, 11.5, -1, "Yes", "No", "No", sync_csv=False)
            self.assertFalse(ok_bad)

            # Update student
            ok_upd, _ = mgr.update_student("TST001", "Test Student Updated", 3, 8.4, 3.0, "Yes", "No", "Yes", sync_csv=False)
            self.assertTrue(ok_upd)
            self.assertEqual(mgr.get_student("TST001")["year"], 3)

            # Record attendance & duplicate prevention
            ok_a1, _ = mgr.record_attendance("TST001", "2026-11-20", "Present", allow_update=False, sync_csv=False)
            self.assertTrue(ok_a1)
            ok_a2, msg_a2 = mgr.record_attendance("TST001", "2026-11-20", "Absent", allow_update=False, sync_csv=False)
            self.assertFalse(ok_a2)
            self.assertIn("Duplicate prevented", msg_a2)

            # Explicit update succeeds
            ok_a3, _ = mgr.record_attendance("TST001", "2026-11-20", "Absent", allow_update=True, sync_csv=False)
            self.assertTrue(ok_a3)

            # CSV import test
            csv_df = pd.DataFrame(
                [
                    {
                        "student_id": "TST003",
                        "student_name": "CSV Imported",
                        "year": 1,
                        "cgpa": 7.2,
                        "distance_from_campus": 18.0,
                        "hostel_status": "No",
                        "part_time_job": "Yes",
                        "extracurricular_activities": "No",
                    }
                ]
            )
            ok_imp, _, stats = mgr.import_students_csv(csv_df, mode="merge", sync_csv=False)
            self.assertTrue(ok_imp)
            self.assertEqual(stats["inserted"], 1)

            # Persistence across new AttendanceManager instance (simulating restart)
            mgr_restarted = AttendanceManager(tmp_db)
            self.assertIsNotNone(mgr_restarted.get_student("TST001"))
            self.assertIsNotNone(mgr_restarted.get_student("TST003"))
            hist = mgr_restarted.get_student_attendance_history("TST001")
            self.assertEqual(hist.iloc[0]["status"], "Absent")

            # Delete student cascades attendance
            ok_del, _ = mgr_restarted.delete_student("TST001", sync_csv=False)
            self.assertTrue(ok_del)
            self.assertIsNone(mgr_restarted.get_student("TST001"))
            self.assertTrue(mgr_restarted.get_student_attendance_history("TST001").empty)

    def test_03_analytics_ml_risk_recommendations_and_reports(self) -> None:
        mgr = AttendanceManager(DB_PATH)
        students = mgr.get_all_students()
        attendance = mgr.get_all_attendance()
        summary = build_student_summary(students, attendance)

        # Dashboard KPIs & Trends
        kpis = compute_dashboard_kpis(summary, attendance)
        self.assertEqual(kpis["total_students"], len(students))
        self.assertEqual(kpis["total_records"], len(attendance))
        self.assertGreater(kpis["average_attendance"], 0)
        self.assertEqual(
            kpis["students_excellent"] + kpis["students_good"] + kpis["students_average"] + kpis["students_critical"],
            kpis["total_students"],
        )

        daily = compute_daily_trends(attendance)
        weekly = compute_weekly_trends(attendance)
        monthly = compute_monthly_trends(attendance)
        yearly = compute_year_wise_stats(summary, attendance)
        dow = compute_day_of_week_stats(attendance)
        growth = compute_growth_or_decline_summary(daily)
        factors = compute_factor_comparisons(summary)
        self.assertFalse(daily.empty)
        self.assertFalse(weekly.empty)
        self.assertFalse(monthly.empty)
        self.assertEqual(len(yearly), 4)
        self.assertFalse(dow.empty)
        self.assertIn("direction", growth)
        self.assertFalse(factors.empty)

        # Temporal Leakage-Free ML Check
        ds, split_meta = prepare_temporal_ml_dataset(students, attendance)
        self.assertLess(split_meta["obs_end"], split_meta["pred_start"])
        self.assertEqual(len(ds), len(students))

        bundle = train_and_evaluate_model(students, attendance, MODEL_PATH)
        self.assertIsNotNone(bundle)
        self.assertTrue(MODEL_PATH.exists())
        self.assertGreater(bundle["metrics"]["accuracy"], 0.4)
        self.assertGreater(bundle["metrics"]["binary_risk_accuracy"], 0.65)

        batch_preds = predict_for_students(students, attendance, bundle)
        self.assertEqual(len(batch_preds), len(students))
        single_pred = predict_single_scenario(
            {
                "year": 2, "cgpa": 5.5, "distance_from_campus": 25.0,
                "hostel_status": "No", "part_time_job": "Yes", "extracurricular_activities": "No",
                "hist_attendance_pct": 52.0, "hist_present_days": 31, "hist_absent_days": 29,
                "hist_recent_14d_pct": 45.0, "hist_trend": -10.0, "hist_max_absence_streak": 5,
            },
            bundle,
        )
        self.assertIn(single_pred["predicted_category"], ["Average", "Critical", "Good", "Excellent"])
        self.assertIn("High Attendance Risk", single_pred["risk_label"])

        # Risk & Recommendations
        risk_df = assess_student_risks(summary, batch_preds)
        self.assertIn("recommended_action", risk_df.columns)
        sample_crit = risk_df.sort_values("attendance_percentage").iloc[0]
        rec = generate_student_recommendations(sample_crit, ml_risk_prob=0.85)
        self.assertTrue(len(rec["recommendations"]) >= 1)

        # All 5 CSV & PDF Reports
        src_label = "Synthetic Sample Dataset"
        for b, fname in [
            generate_overall_csv(summary),
            generate_overall_pdf(summary, kpis, monthly, src_label),
            generate_individual_csv(sample_crit, mgr.get_student_attendance_history(sample_crit["student_id"])),
            generate_individual_pdf(sample_crit, mgr.get_student_attendance_history(sample_crit["student_id"]), src_label, 0.85, "Critical"),
            generate_at_risk_csv(risk_df),
            generate_at_risk_pdf(risk_df, src_label),
            generate_monthly_csv(monthly),
            generate_monthly_pdf(monthly, src_label),
            generate_ml_eval_csv(bundle),
            generate_ml_eval_pdf(bundle, src_label),
        ]:
            self.assertGreater(len(b), 100, f"Empty output for {fname}")
            if fname.endswith(".pdf"):
                self.assertTrue(b.startswith(b"%PDF"), f"Invalid PDF header for {fname}")

    def test_04_streamlit_all_pages_render(self) -> None:
        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parent.parent / "app.py")
        at = AppTest.from_file(app_path, default_timeout=30)
        at.run()
        self.assertFalse(at.exception, f"Dashboard exception: {at.exception}")

        pages = [
            "Overview Dashboard",
            "Student Management",
            "Attendance Tracking",
            "ML Risk Prediction",
            "At-Risk Students",
            "Trend Analytics",
            "AI Recommendations",
            "Reports & Exports",
        ]
        for page_name in pages:
            at.sidebar.radio[0].set_value(page_name).run()
            self.assertFalse(at.exception, f"Exception on page '{page_name}': {at.exception}")

        # Also test Dark Mode toggle on Dashboard
        at.sidebar.radio[1].set_value("Dark").run()
        at.sidebar.radio[0].set_value("Overview Dashboard").run()
        self.assertFalse(at.exception, f"Dark mode exception: {at.exception}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
