"""Main Streamlit application for AI Student Attendance Analyzer.

Company: Data Alcott Systems | Task ID: AI-LT-009 | Student Code: DAS015038
"""

from __future__ import annotations

from datetime import date
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    INTERNSHIP_INFO,
    STATUS_COLORS,
    YEAR_LABELS,
    YEAR_OPTIONS,
    ensure_directories,
)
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
from src.prediction import (
    ensure_model_trained,
    predict_for_students,
    predict_single_scenario,
)
from src.preprocessing import build_inference_features, build_student_summary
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
from src.ui_components import (
    inject_custom_css,
    render_kpi_card,
    render_page_header,
    style_plotly_figure,
)

st.set_page_config(
    page_title="AI Student Attendance Analyzer | Data Alcott Systems",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ensure_directories()


@st.cache_resource
def get_manager() -> AttendanceManager:
    mgr = AttendanceManager()
    mgr.initialize_database(auto_seed=True)
    return mgr


def load_app_state(manager: AttendanceManager) -> Dict[str, Any]:
    students_df = manager.get_all_students()
    attendance_df = manager.get_all_attendance()
    summary_df = build_student_summary(students_df, attendance_df)
    dataset_source = manager.get_metadata(
        "dataset_source", "Synthetic Sample Dataset (320 students, 90 working days)"
    )
    model_bundle = ensure_model_trained(students_df, attendance_df)
    ml_preds_df = (
        predict_for_students(students_df, attendance_df, model_bundle)
        if model_bundle is not None and not students_df.empty
        else pd.DataFrame()
    )
    risk_df = assess_student_risks(summary_df, ml_preds_df)
    return {
        "students_df": students_df,
        "attendance_df": attendance_df,
        "summary_df": summary_df,
        "risk_df": risk_df,
        "ml_preds_df": ml_preds_df,
        "model_bundle": model_bundle,
        "dataset_source": dataset_source,
    }


# ----------------------------------------------------------------------
# Page 1: Overview Dashboard
# ----------------------------------------------------------------------
def render_dashboard(state: Dict[str, Any], theme: Dict[str, str]) -> None:
    render_page_header(
        "Executive Attendance Dashboard",
        "Real-time institutional attendance KPIs, distribution analytics, and risk overview",
        state["dataset_source"],
    )

    summary_df = state["summary_df"]
    attendance_df = state["attendance_df"]
    kpis = compute_dashboard_kpis(summary_df, attendance_df)
    monthly_df = compute_monthly_trends(attendance_df)
    year_df = compute_year_wise_stats(summary_df, attendance_df)

    # Top KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Students",
            f"{kpis['total_students']:,}",
            "Active enrolled records",
            "#2563EB",
        )
    with c2:
        render_kpi_card(
            "Total Attendance Records",
            f"{kpis['total_records']:,}",
            f"{kpis['total_present']:,} Present · {kpis['total_absent']:,} Absent",
            "#0EA5E9",
        )
    with c3:
        render_kpi_card(
            "Average Attendance",
            f"{kpis['average_attendance']:.2f}%",
            f"Overall session rate: {kpis['overall_present_rate']:.2f}%",
            "#10B981" if kpis["average_attendance"] >= 75 else "#F59E0B",
        )
    with c4:
        at_risk_pct = (
            (kpis["students_at_risk"] / kpis["total_students"] * 100.0)
            if kpis["total_students"]
            else 0.0
        )
        render_kpi_card(
            "Students At Risk (<75%)",
            f"{kpis['students_at_risk']:,}",
            f"{at_risk_pct:.1f}% of cohort · {kpis['students_critical']} Critical (<60%)",
            "#EF4444",
        )

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    # Second KPI Row: Distribution Breakdown
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        render_kpi_card(
            "Excellent (>=90%)",
            f"{kpis['students_excellent']:,}",
            "Honor attendance tier",
            CATEGORY_COLORS["Excellent"],
        )
    with d2:
        render_kpi_card(
            "Good (75% - 89.99%)",
            f"{kpis['students_good']:,}",
            "Compliant standing",
            CATEGORY_COLORS["Good"],
        )
    with d3:
        render_kpi_card(
            "Average (60% - 74.99%)",
            f"{kpis['students_average']:,}",
            "Moderate attendance risk",
            CATEGORY_COLORS["Average"],
        )
    with d4:
        render_kpi_card(
            "Critical (<60%)",
            f"{kpis['students_critical']:,}",
            "Immediate intervention required",
            CATEGORY_COLORS["Critical"],
        )

    st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)

    if summary_df.empty or attendance_df.empty:
        st.info("Add students and attendance records to display interactive dashboard charts.")
        return

    # Row 1: Attendance Distribution Pie + Monthly Trend Line
    col_l, col_r = st.columns([1, 1.35])
    with col_l:
        dist_df = kpis["category_distribution"]
        fig_pie = px.pie(
            dist_df,
            names="Category",
            values="Count",
            color="Category",
            color_discrete_map=CATEGORY_COLORS,
            hole=0.52,
            title="Attendance Category Distribution",
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(style_plotly_figure(fig_pie, theme, 370), width="stretch")

    with col_r:
        fig_month = go.Figure()
        fig_month.add_trace(
            go.Scatter(
                x=monthly_df["month_label"],
                y=monthly_df["attendance_pct"],
                mode="lines+markers+text",
                text=[f"{v:.1f}%" for v in monthly_df["attendance_pct"]],
                textposition="top center",
                name="Monthly Attendance %",
                line=dict(color="#2563EB", width=3),
                marker=dict(size=8),
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.10)",
            )
        )
        fig_month.add_hline(
            y=75.0,
            line_dash="dash",
            line_color="#EF4444",
            annotation_text="75% Minimum Requirement",
        )
        fig_month.update_layout(
            title="Monthly Attendance Trend",
            yaxis_title="Attendance (%)",
            yaxis=dict(range=[max(0, monthly_df["attendance_pct"].min() - 12), 102]),
        )
        st.plotly_chart(style_plotly_figure(fig_month, theme, 370), width="stretch")

    # Row 2: Year-wise Bar + Present vs Absent
    col_l2, col_r2 = st.columns([1.2, 1])
    with col_l2:
        fig_year = px.bar(
            year_df,
            x="year_label",
            y="avg_attendance_pct",
            text=year_df["avg_attendance_pct"].apply(lambda v: f"{v:.1f}%"),
            color="avg_attendance_pct",
            color_continuous_scale="Blues",
            hover_data=["student_count", "avg_cgpa", "at_risk_count"],
            title="Year-wise Average Attendance (%)",
        )
        fig_year.update_traces(textposition="outside")
        fig_year.update_layout(coloraxis_showscale=False, yaxis_range=[0, 105], xaxis_title="")
        st.plotly_chart(style_plotly_figure(fig_year, theme, 360), width="stretch")

    with col_r2:
        pa_df = pd.DataFrame(
            {
                "Status": ["Present", "Absent"],
                "Records": [kpis["total_present"], kpis["total_absent"]],
            }
        )
        fig_pa = px.bar(
            pa_df,
            x="Status",
            y="Records",
            color="Status",
            color_discrete_map=STATUS_COLORS,
            text=pa_df["Records"].apply(lambda v: f"{v:,}"),
            title="Overall Present vs Absent Records",
        )
        fig_pa.update_traces(textposition="outside")
        fig_pa.update_layout(showlegend=False, yaxis_range=[0, max(10, pa_df["Records"].max() * 1.15)])
        st.plotly_chart(style_plotly_figure(fig_pa, theme, 360), width="stretch")

    # Row 3: Attendance Risk Distribution + Student Performance Comparison
    col_l3, col_r3 = st.columns([1, 1.35])
    with col_l3:
        risk_buckets = pd.DataFrame(
            {
                "Risk Tier": ["Safe (>=75%)", "Moderate Risk (60-74.9%)", "Critical Risk (<60%)"],
                "Students": [
                    kpis["students_excellent"] + kpis["students_good"],
                    kpis["students_average"],
                    kpis["students_critical"],
                ],
            }
        )
        fig_risk = px.bar(
            risk_buckets,
            x="Risk Tier",
            y="Students",
            color="Risk Tier",
            color_discrete_map={
                "Safe (>=75%)": "#10B981",
                "Moderate Risk (60-74.9%)": "#F59E0B",
                "Critical Risk (<60%)": "#EF4444",
            },
            text="Students",
            title="Attendance Risk Distribution",
        )
        fig_risk.update_traces(textposition="outside")
        fig_risk.update_layout(showlegend=False, yaxis_range=[0, max(5, risk_buckets["Students"].max() * 1.18)], xaxis_title="")
        st.plotly_chart(style_plotly_figure(fig_risk, theme, 360), width="stretch")

    with col_r3:
        fig_perf = px.scatter(
            summary_df,
            x="cgpa",
            y="attendance_percentage",
            color="attendance_category",
            color_discrete_map=CATEGORY_COLORS,
            category_orders={"attendance_category": CATEGORY_ORDER},
            hover_data=["student_id", "student_name", "year", "distance_from_campus", "part_time_job"],
            title="Student Performance Comparison: CGPA vs Attendance %",
            labels={"cgpa": "CGPA", "attendance_percentage": "Attendance (%)", "attendance_category": "Category"},
        )
        fig_perf.add_hline(y=75.0, line_dash="dash", line_color="#EF4444")
        st.plotly_chart(style_plotly_figure(fig_perf, theme, 360), width="stretch")


# ----------------------------------------------------------------------
# Page 2: Student Management (CRUD + CSV Import/Export)
# ----------------------------------------------------------------------
def render_student_management(manager: AttendanceManager, state: Dict[str, Any]) -> None:
    render_page_header(
        "Student Management",
        "Complete CRUD operations, filtering, validation, and CSV dataset import/export",
        state["dataset_source"],
    )

    summary_df = state["summary_df"]
    tab_dir, tab_add, tab_edit, tab_csv = st.tabs(
        ["Student Directory", "Add Student", "Edit / Delete Student", "Import / Export CSV"]
    )

    with tab_dir:
        f1, f2, f3 = st.columns([2, 1, 1])
        with f1:
            search_q = st.text_input("Search by Student ID or Name", placeholder="e.g., STU0012 or Aarav")
        with f2:
            year_filter = st.selectbox("Filter by Year", ["All Years"] + [YEAR_LABELS[y] for y in YEAR_OPTIONS])
        with f3:
            cat_filter = st.selectbox("Filter by Category", ["All Categories"] + CATEGORY_ORDER)

        filtered = summary_df.copy()
        if search_q.strip():
            q = search_q.strip().lower()
            filtered = filtered[
                filtered["student_id"].str.lower().str.contains(q, na=False)
                | filtered["student_name"].str.lower().str.contains(q, na=False)
            ]
        if year_filter != "All Years":
            yr_num = {v: k for k, v in YEAR_LABELS.items()}[year_filter]
            filtered = filtered[filtered["year"] == yr_num]
        if cat_filter != "All Categories":
            filtered = filtered[filtered["attendance_category"] == cat_filter]

        st.caption(f"Showing {len(filtered)} of {len(summary_df)} students")
        display_cols = [
            "student_id", "student_name", "year", "cgpa", "distance_from_campus",
            "hostel_status", "part_time_job", "extracurricular_activities",
            "present_days", "total_working_days", "attendance_percentage", "attendance_category",
        ]
        st.dataframe(
            filtered[display_cols],
            hide_index=True,
            column_config={
                "student_id": "ID",
                "student_name": "Name",
                "year": "Year",
                "cgpa": st.column_config.NumberColumn("CGPA", format="%.2f"),
                "distance_from_campus": st.column_config.NumberColumn("Distance (km)", format="%.1f"),
                "hostel_status": "Hostel",
                "part_time_job": "Part-Time Job",
                "extracurricular_activities": "Extracurricular",
                "present_days": "Present",
                "total_working_days": "Working Days",
                "attendance_percentage": st.column_config.ProgressColumn(
                    "Attendance %", min_value=0, max_value=100, format="%.1f%%"
                ),
                "attendance_category": "Category",
            },
        )
        csv_bytes = filtered[display_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Export Filtered Students (CSV)",
            data=csv_bytes,
            file_name="filtered_students.csv",
            mime="text/csv",
        )

    with tab_add:
        st.subheader("Register New Student")
        with st.form("add_student_form", clear_on_submit=True):
            c1, c2 = st.columns(2)
            with c1:
                new_id = st.text_input("Student ID *", placeholder="e.g., STU0321")
                new_name = st.text_input("Student Name *", placeholder="Full Name")
                new_year = st.selectbox("Academic Year *", YEAR_OPTIONS, format_func=lambda y: YEAR_LABELS[y])
                new_cgpa = st.number_input("CGPA (0.0 - 10.0) *", min_value=0.0, max_value=10.0, value=7.5, step=0.1)
            with c2:
                new_dist = st.number_input("Distance from Campus (km) *", min_value=0.0, max_value=500.0, value=6.0, step=0.5)
                new_hostel = st.selectbox("Hostel Status *", ["No", "Yes"])
                new_job = st.selectbox("Part-Time Job *", ["No", "Yes"])
                new_extra = st.selectbox("Extracurricular Activities *", ["No", "Yes"])

            submitted = st.form_submit_button("Add Student", type="primary")
            if submitted:
                ok, msg = manager.add_student(
                    new_id, new_name, new_year, new_cgpa, new_dist, new_hostel, new_job, new_extra
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

    with tab_edit:
        if summary_df.empty:
            st.info("No students available to edit.")
        else:
            options = {
                f"{r['student_id']} — {r['student_name']}": r["student_id"]
                for _, r in summary_df.iterrows()
            }
            selected_label = st.selectbox("Select Student to Edit or Delete", list(options.keys()))
            selected_sid = options[selected_label]
            rec = manager.get_student(selected_sid)
            if rec:
                with st.form("edit_student_form"):
                    c1, c2 = st.columns(2)
                    with c1:
                        st.text_input("Student ID (Immutable)", value=rec["student_id"], disabled=True)
                        e_name = st.text_input("Student Name", value=rec["student_name"])
                        e_year = st.selectbox(
                            "Academic Year",
                            YEAR_OPTIONS,
                            index=YEAR_OPTIONS.index(int(rec["year"])),
                            format_func=lambda y: YEAR_LABELS[y],
                        )
                        e_cgpa = st.number_input("CGPA", min_value=0.0, max_value=10.0, value=float(rec["cgpa"]), step=0.1)
                    with c2:
                        e_dist = st.number_input("Distance from Campus (km)", min_value=0.0, max_value=500.0, value=float(rec["distance_from_campus"]), step=0.5)
                        e_hostel = st.selectbox("Hostel Status", ["No", "Yes"], index=0 if rec["hostel_status"] == "No" else 1)
                        e_job = st.selectbox("Part-Time Job", ["No", "Yes"], index=0 if rec["part_time_job"] == "No" else 1)
                        e_extra = st.selectbox("Extracurricular Activities", ["No", "Yes"], index=0 if rec["extracurricular_activities"] == "No" else 1)

                    save_btn = st.form_submit_button("Save Changes", type="primary")
                    if save_btn:
                        ok, msg = manager.update_student(
                            rec["student_id"], e_name, e_year, e_cgpa, e_dist, e_hostel, e_job, e_extra
                        )
                        if ok:
                            st.success(msg)
                            st.rerun()
                        else:
                            st.error(msg)

                st.divider()
                st.subheader("Danger Zone: Delete Student")
                confirm_del = st.checkbox(
                    f"Confirm permanent deletion of {rec['student_id']} ({rec['student_name']}) and all attendance history."
                )
                if st.button("Delete Student", type="secondary", disabled=not confirm_del):
                    ok, msg = manager.delete_student(rec["student_id"])
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)

    with tab_csv:
        st.subheader("Import CSV Datasets")
        col_s, col_a = st.columns(2)

        with col_s:
            st.markdown("**1. Upload Students CSV**")
            st.caption("Required columns: `student_id, student_name, year, cgpa, distance_from_campus, hostel_status, part_time_job, extracurricular_activities`")
            s_template = summary_df.head(5)[
                [
                    "student_id", "student_name", "year", "cgpa", "distance_from_campus",
                    "hostel_status", "part_time_job", "extracurricular_activities",
                ]
            ].to_csv(index=False).encode("utf-8")
            st.download_button("Download Sample Students CSV Template", s_template, "students_template.csv", "text/csv")

            s_file = st.file_uploader("Choose Students CSV", type=["csv"], key="upload_students_csv")
            s_mode = st.radio("Import Mode (Students)", ["merge", "replace"], horizontal=True, format_func=lambda m: "Merge (Add New Only)" if m == "merge" else "Replace Entire Database")
            if s_file is not None and st.button("Import Students CSV", type="primary"):
                try:
                    up_df = pd.read_csv(s_file)
                    ok, msg, stats = manager.import_students_csv(up_df, mode=s_mode)
                    if ok:
                        st.success(msg)
                        st.json(stats)
                        st.rerun()
                    else:
                        st.error(msg)
                except Exception as exc:
                    st.error(f"Failed to parse CSV: {exc}")

        with col_a:
            st.markdown("**2. Upload Attendance CSV**")
            st.caption("Required columns: `student_id, date (YYYY-MM-DD), status (Present/Absent)`")
            a_template = state["attendance_df"].head(10).to_csv(index=False).encode("utf-8")
            st.download_button("Download Sample Attendance CSV Template", a_template, "attendance_template.csv", "text/csv")

            a_file = st.file_uploader("Choose Attendance CSV", type=["csv"], key="upload_attendance_csv")
            a_mode = st.radio("Import Mode (Attendance)", ["merge", "replace"], horizontal=True, format_func=lambda m: "Merge (Skip Duplicates)" if m == "merge" else "Replace Attendance Records")
            if a_file is not None and st.button("Import Attendance CSV", type="primary"):
                try:
                    up_df = pd.read_csv(a_file)
                    ok, msg, stats = manager.import_attendance_csv(up_df, mode=a_mode)
                    if ok:
                        st.success(msg)
                        st.json(stats)
                        st.rerun()
                    else:
                        st.error(msg)
                except Exception as exc:
                    st.error(f"Failed to parse CSV: {exc}")


# ----------------------------------------------------------------------
# Page 3: Attendance Tracking
# ----------------------------------------------------------------------
def render_attendance_tracking(manager: AttendanceManager, state: Dict[str, Any], theme: Dict[str, str]) -> None:
    render_page_header(
        "Attendance Tracking System",
        "Record daily attendance, prevent duplicates, update logs, and inspect individual history",
        state["dataset_source"],
    )

    students_df = state["students_df"]
    summary_df = state["summary_df"]
    if students_df.empty:
        st.warning("No students registered. Please add students in Student Management first.")
        return

    tab_mark, tab_daily, tab_history = st.tabs(
        ["Mark / Update Attendance", "Daily Attendance View", "Individual Student History"]
    )

    with tab_mark:
        c1, c2 = st.columns([1, 1.15])
        with c1:
            st.subheader("Single Student Attendance Entry")
            selected_date = st.date_input("Select Attendance Date", value=date(2026, 11, 27), key="single_att_date")
            student_options = {
                f"{r['student_id']} — {r['student_name']} (Year {r['year']})": r["student_id"]
                for _, r in students_df.iterrows()
            }
            sel_stu_label = st.selectbox("Select Student", list(student_options.keys()), key="single_att_stu")
            sel_sid = student_options[sel_stu_label]
            status_choice = st.radio("Attendance Status", ["Present", "Absent"], horizontal=True)
            allow_update = st.checkbox("Allow updating if an entry already exists for this student & date", value=False)

            if st.button("Submit Attendance Record", type="primary"):
                ok, msg = manager.record_attendance(
                    sel_sid, selected_date.isoformat(), status_choice, allow_update=allow_update
                )
                if ok:
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        with c2:
            st.subheader("Batch Attendance Update (By Year)")
            batch_date = st.date_input("Batch Date", value=date(2026, 11, 27), key="batch_att_date")
            batch_year = st.selectbox("Select Academic Year", YEAR_OPTIONS, format_func=lambda y: YEAR_LABELS[y], key="batch_year")
            overwrite_batch = st.checkbox("Overwrite existing entries for this date", value=False)

            yr_students = students_df[students_df["year"] == batch_year].copy()
            existing_day = manager.get_attendance_by_date(batch_date.isoformat())
            existing_map = dict(zip(existing_day["student_id"], existing_day["status"])) if not existing_day.empty else {}

            yr_students["current_status"] = yr_students["student_id"].map(existing_map).fillna("Present")
            yr_students["mark_present"] = yr_students["current_status"] == "Present"

            edited_batch = st.data_editor(
                yr_students[["student_id", "student_name", "current_status", "mark_present"]].head(40),
                hide_index=True,
                disabled=["student_id", "student_name", "current_status"],
                column_config={
                    "student_id": "ID",
                    "student_name": "Student Name",
                    "current_status": "Logged Status",
                    "mark_present": st.column_config.CheckboxColumn("Present?"),
                },
                key="batch_editor",
            )
            if st.button("Save Batch Attendance", type="primary"):
                records = {
                    row["student_id"]: ("Present" if row["mark_present"] else "Absent")
                    for _, row in edited_batch.iterrows()
                }
                processed, skipped, msg = manager.bulk_record_attendance(
                    batch_date.isoformat(), records, overwrite=overwrite_batch
                )
                if processed > 0:
                    st.success(msg)
                    st.rerun()
                else:
                    st.warning(msg)

    with tab_daily:
        view_date = st.date_input("Inspect Date", value=date(2026, 11, 27), key="view_daily_date")
        day_df = manager.get_attendance_by_date(view_date.isoformat())
        if day_df.empty:
            st.info(f"No attendance records found for {view_date.isoformat()}.")
        else:
            p_cnt = int((day_df["status"] == "Present").sum())
            a_cnt = int((day_df["status"] == "Absent").sum())
            rate = (p_cnt / len(day_df)) * 100.0
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_kpi_card("Marked Students", f"{len(day_df)}", view_date.isoformat(), "#2563EB")
            with m2:
                render_kpi_card("Present", f"{p_cnt}", "Attended session", "#10B981")
            with m3:
                render_kpi_card("Absent", f"{a_cnt}", "Missed session", "#EF4444")
            with m4:
                render_kpi_card("Daily Attendance Rate", f"{rate:.2f}%", "Present / Marked", "#0EA5E9")

            st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)
            st.dataframe(day_df, hide_index=True)

    with tab_history:
        hist_options = {
            f"{r['student_id']} — {r['student_name']} ({r['attendance_percentage']:.1f}%)": r["student_id"]
            for _, r in summary_df.iterrows()
        }
        chosen_lbl = st.selectbox("Select Student to Inspect History", list(hist_options.keys()), key="hist_stu_select")
        chosen_sid = hist_options[chosen_lbl]
        stu_row = summary_df[summary_df["student_id"] == chosen_sid].iloc[0]
        hist_df = manager.get_student_attendance_history(chosen_sid)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Present Days", f"{int(stu_row['present_days'])}", "Recorded present", "#10B981")
        with k2:
            render_kpi_card("Absent Days", f"{int(stu_row['absent_days'])}", "Recorded absent", "#EF4444")
        with k3:
            render_kpi_card("Total Working Days", f"{int(stu_row['total_working_days'])}", "Formula denominator", "#2563EB")
        with k4:
            render_kpi_card(
                "Attendance Percentage",
                f"{stu_row['attendance_percentage']:.2f}%",
                f"Category: {stu_row['attendance_category']}",
                CATEGORY_COLORS.get(stu_row["attendance_category"], "#2563EB"),
            )

        st.markdown("**Attendance Progress Indicator** `[(Present Days / Total Working Days) × 100]`")
        st.progress(min(1.0, max(0.0, float(stu_row["attendance_percentage"]) / 100.0)))

        if not hist_df.empty:
            traj = hist_df.sort_values("date").copy()
            traj["cum_pct"] = ((traj["status"] == "Present").cumsum() / np.arange(1, len(traj) + 1)) * 100.0
            fig_traj = px.line(
                traj,
                x="date",
                y="cum_pct",
                title=f"Cumulative Attendance Trajectory — {stu_row['student_name']}",
                labels={"date": "Date", "cum_pct": "Cumulative Attendance (%)"},
            )
            fig_traj.add_hline(y=75.0, line_dash="dash", line_color="#EF4444", annotation_text="75% Target")
            fig_traj.update_yaxes(range=[0, 104])
            st.plotly_chart(style_plotly_figure(fig_traj, theme, 320), width="stretch")

            st.dataframe(hist_df, hide_index=True)


# ----------------------------------------------------------------------
# Page 4: Machine Learning Prediction & Evaluation
# ----------------------------------------------------------------------
def render_ml_module(manager: AttendanceManager, state: Dict[str, Any], theme: Dict[str, str]) -> None:
    render_page_header(
        "Machine Learning Risk Prediction (Random Forest)",
        "Leakage-free temporal forecasting, feature importance analysis, and evaluation metrics",
        state["dataset_source"],
    )

    students_df = state["students_df"]
    attendance_df = state["attendance_df"]
    model_bundle = state["model_bundle"]

    tab_pred, tab_eval = st.tabs(["Predict Student Risk", "Model Training & Evaluation"])

    with tab_pred:
        if model_bundle is None:
            st.warning("Model requires at least 12 distinct attendance dates to train. Please train in the Evaluation tab once sufficient data is present.")
            return

        mode = st.radio(
            "Prediction Mode",
            ["Existing Student Forecast", "Custom What-If Scenario Simulator", "Full Cohort Risk Forecast"],
            horizontal=True,
        )

        if mode == "Existing Student Forecast":
            feat_df = build_inference_features(students_df, attendance_df)
            options = {
                f"{r['student_id']} — {r['student_name']} (Year {int(r['year'])})": r["student_id"]
                for _, r in feat_df.iterrows()
            }
            sel_lbl = st.selectbox("Choose Student", list(options.keys()))
            sid = options[sel_lbl]
            stu_feat = feat_df[feat_df["student_id"] == sid].iloc[0]

            pred_res = predict_single_scenario(
                {
                    "year": stu_feat["year"],
                    "cgpa": stu_feat["cgpa"],
                    "distance_from_campus": stu_feat["distance_from_campus"],
                    "hostel_status": stu_feat["hostel_status"],
                    "part_time_job": stu_feat["part_time_job"],
                    "extracurricular_activities": stu_feat["extracurricular_activities"],
                    "hist_attendance_pct": stu_feat["hist_attendance_pct"] if pd.notna(stu_feat["hist_attendance_pct"]) else 75.0,
                    "hist_present_days": stu_feat["hist_present_days"] if pd.notna(stu_feat["hist_present_days"]) else 0,
                    "hist_absent_days": stu_feat["hist_absent_days"] if pd.notna(stu_feat["hist_absent_days"]) else 0,
                    "hist_recent_14d_pct": stu_feat["hist_recent_14d_pct"] if pd.notna(stu_feat["hist_recent_14d_pct"]) else 75.0,
                    "hist_trend": stu_feat["hist_trend"] if pd.notna(stu_feat["hist_trend"]) else 0.0,
                    "hist_max_absence_streak": stu_feat["hist_max_absence_streak"] if pd.notna(stu_feat["hist_max_absence_streak"]) else 0,
                },
                model_bundle,
            )

            _render_prediction_output(pred_res, theme)

        elif mode == "Custom What-If Scenario Simulator":
            with st.form("what_if_form"):
                c1, c2, c3 = st.columns(3)
                with c1:
                    w_year = st.selectbox("Year", YEAR_OPTIONS, format_func=lambda y: YEAR_LABELS[y])
                    w_cgpa = st.slider("CGPA", 4.0, 10.0, 7.2, 0.1)
                    w_dist = st.slider("Distance from Campus (km)", 0.0, 45.0, 12.0, 0.5)
                    w_hostel = st.selectbox("Hostel Status", ["No", "Yes"])
                with c2:
                    w_job = st.selectbox("Part-Time Job", ["No", "Yes"])
                    w_extra = st.selectbox("Extracurricular Activities", ["No", "Yes"])
                    w_hist_pct = st.slider("Historical Attendance (%)", 20.0, 100.0, 74.0, 1.0)
                    w_recent = st.slider("Recent 14-Day Attendance (%)", 10.0, 100.0, 68.0, 1.0)
                with c3:
                    w_days = st.number_input("Observed Working Days", 10, 120, 60)
                    w_streak = st.slider("Max Consecutive Absences", 0, 15, 3)
                    w_present = int(round((w_hist_pct / 100.0) * w_days))
                    w_absent = int(w_days - w_present)
                    w_trend = round(w_recent - w_hist_pct, 2)
                    st.metric("Derived Trend Delta", f"{w_trend:+.1f}%")

                run_sim = st.form_submit_button("Run ML Risk Prediction", type="primary")
            if run_sim:
                pred_res = predict_single_scenario(
                    {
                        "year": w_year,
                        "cgpa": w_cgpa,
                        "distance_from_campus": w_dist,
                        "hostel_status": w_hostel,
                        "part_time_job": w_job,
                        "extracurricular_activities": w_extra,
                        "hist_attendance_pct": w_hist_pct,
                        "hist_present_days": w_present,
                        "hist_absent_days": w_absent,
                        "hist_recent_14d_pct": w_recent,
                        "hist_trend": w_trend,
                        "hist_max_absence_streak": w_streak,
                    },
                    model_bundle,
                )
                _render_prediction_output(pred_res, theme)

        else:
            preds_df = state["ml_preds_df"]
            if not preds_df.empty:
                merged = state["summary_df"][
                    ["student_id", "student_name", "year", "cgpa", "attendance_percentage"]
                ].merge(preds_df, on="student_id")
                merged = merged.sort_values("risk_probability", ascending=False)
                st.dataframe(
                    merged[
                        [
                            "student_id", "student_name", "year", "cgpa",
                            "attendance_percentage", "predicted_category",
                            "ml_risk_label", "risk_probability", "confidence",
                        ]
                    ],
                    hide_index=True,
                    column_config={
                        "attendance_percentage": st.column_config.NumberColumn("Current Att %", format="%.1f%%"),
                        "risk_probability": st.column_config.ProgressColumn("At-Risk Prob", min_value=0, max_value=1, format="%.2f"),
                        "confidence": st.column_config.NumberColumn("Confidence", format="%.2f"),
                    },
                )

    with tab_eval:
        c_top1, c_top2 = st.columns([3, 1])
        with c_top1:
            st.markdown(
                "**Zero-Leakage Chronological Validation**: Historical features are computed strictly from the "
                "first 67% of working days, and the target label is computed strictly from the remaining future 33% of days."
            )
        with c_top2:
            if st.button("Retrain Random Forest Model", type="primary", width="stretch"):
                try:
                    new_bundle = train_and_evaluate_model(students_df, attendance_df)
                    st.success(f"Model retrained and saved via Joblib ({new_bundle['trained_at']}).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Training failed: {exc}")

        if model_bundle is None:
            st.info("No trained model found yet.")
            return

        metrics = model_bundle["metrics"]
        split_meta = model_bundle["split_meta"]
        st.caption(
            f"Model: {model_bundle['model_type']} | Trained: {model_bundle['trained_at']} | "
            f"Observation Window: {split_meta['obs_start']} to {split_meta['obs_end']} ({split_meta['observation_days']}d) | "
            f"Future Target Window: {split_meta['pred_start']} to {split_meta['pred_end']} ({split_meta['prediction_days']}d)"
        )

        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            render_kpi_card("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%", f"{metrics['test_samples']} test students", "#2563EB")
        with m2:
            render_kpi_card("Weighted Precision", f"{metrics['precision_weighted']:.3f}", f"Macro: {metrics['precision_macro']:.3f}", "#0EA5E9")
        with m3:
            render_kpi_card("Weighted Recall", f"{metrics['recall_weighted']:.3f}", f"Macro: {metrics['recall_macro']:.3f}", "#6366F1")
        with m4:
            render_kpi_card("Weighted F1", f"{metrics['f1_weighted']:.3f}", f"Macro: {metrics['f1_macro']:.3f}", "#8B5CF6")
        with m5:
            render_kpi_card("At-Risk Binary Acc", f"{metrics['binary_risk_accuracy'] * 100:.2f}%", f"Risk F1: {metrics['binary_risk_f1']:.3f}", "#10B981")

        st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

        col_cm, col_fi = st.columns(2)
        with col_cm:
            labels = metrics["labels"]
            cm = np.array(metrics["confusion_matrix"])
            fig_cm = px.imshow(
                cm,
                x=labels,
                y=labels,
                text_auto=True,
                color_continuous_scale="Blues",
                labels=dict(x="Predicted Category", y="Actual Category", color="Count"),
                title="Confusion Matrix (Held-Out Test Set)",
            )
            st.plotly_chart(style_plotly_figure(fig_cm, theme, 380), width="stretch")

        with col_fi:
            fi_df = metrics["feature_importance_df"].sort_values("importance", ascending=True)
            fig_fi = px.bar(
                fi_df,
                x="importance",
                y="feature_name",
                orientation="h",
                text=fi_df["importance"].apply(lambda v: f"{v:.3f}"),
                title="Random Forest Feature Importance",
                labels={"importance": "Importance Score", "feature_name": ""},
            )
            fig_fi.update_traces(marker_color="#2563EB", textposition="outside")
            fig_fi.update_xaxes(range=[0, max(0.1, fi_df["importance"].max() * 1.18)])
            st.plotly_chart(style_plotly_figure(fig_fi, theme, 380), width="stretch")

        st.subheader("Classification Report")
        st.dataframe(metrics["classification_report_df"], hide_index=True)

        with st.expander("Model Assumptions & Limitations (Academic Transparency)", expanded=True):
            for lim in model_bundle.get("limitations", []):
                st.markdown(f"- {lim}")


def _render_prediction_output(pred_res: Dict[str, Any], theme: Dict[str, str]) -> None:
    c1, c2, c3, c4 = st.columns(4)
    cat = pred_res["predicted_category"]
    risk_lbl = pred_res["risk_label"]
    risk_color = "#EF4444" if "High" in risk_lbl else "#10B981"
    with c1:
        render_kpi_card("Predicted Category", cat, "Forecasted tier", CATEGORY_COLORS.get(cat, "#2563EB"))
    with c2:
        render_kpi_card("Risk Classification", risk_lbl, "Threshold: <75% attendance", risk_color)
    with c3:
        render_kpi_card("At-Risk Probability", f"{pred_res['risk_probability'] * 100:.1f}%", "P(Average) + P(Critical)", risk_color)
    with c4:
        render_kpi_card("Model Confidence", f"{pred_res['confidence'] * 100:.1f}%", "Top class probability", "#2563EB")

    prob_df = pd.DataFrame(
        [
            {"Category": k, "Probability": v * 100.0}
            for k, v in pred_res["class_probabilities"].items()
        ]
    )
    fig_p = px.bar(
        prob_df,
        x="Category",
        y="Probability",
        color="Category",
        color_discrete_map=CATEGORY_COLORS,
        text=prob_df["Probability"].apply(lambda v: f"{v:.1f}%"),
        title="Predicted Class Probability Distribution (%)",
    )
    fig_p.update_traces(textposition="outside")
    fig_p.update_layout(showlegend=False, yaxis_range=[0, 108])
    st.plotly_chart(style_plotly_figure(fig_p, theme, 320), width="stretch")


# ----------------------------------------------------------------------
# Page 5: At-Risk Students
# ----------------------------------------------------------------------
def render_at_risk_page(state: Dict[str, Any]) -> None:
    render_page_header(
        "At-Risk Student Assessment",
        "Automated classification: Excellent (>=90%), Good (75-89.99%), Average (60-74.99%), Critical (<60%)",
        state["dataset_source"],
    )

    risk_df = state["risk_df"]
    if risk_df.empty:
        st.info("No student records available.")
        return

    at_risk_only = risk_df[risk_df["attendance_percentage"] < 75.0]
    crit_df = risk_df[risk_df["attendance_percentage"] < 60.0]
    avg_df = risk_df[(risk_df["attendance_percentage"] >= 60.0) & (risk_df["attendance_percentage"] < 75.0)]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total At-Risk (<75%)", f"{len(at_risk_only)}", "Require monitoring or intervention", "#EF4444")
    with c2:
        render_kpi_card("Critical (<60%)", f"{len(crit_df)}", "Urgent academic intervention", CATEGORY_COLORS["Critical"])
    with c3:
        render_kpi_card("Average (60-74.99%)", f"{len(avg_df)}", "Recovery plan advised", CATEGORY_COLORS["Average"])
    with c4:
        mean_cgpa = float(at_risk_only["cgpa"].mean()) if not at_risk_only.empty else 0.0
        render_kpi_card("Mean CGPA (At-Risk)", f"{mean_cgpa:.2f}", "Academic correlation indicator", "#6366F1")

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    f1, f2, f3, f4 = st.columns([1.2, 1, 1.4, 1.2])
    with f1:
        cat_opt = st.selectbox("Risk Category Filter", ["All At-Risk (<75%)", "Critical (<60%)", "Average (60-74.99%)", "All Categories"])
    with f2:
        yr_opt = st.selectbox("Academic Year", ["All"] + [YEAR_LABELS[y] for y in YEAR_OPTIONS])
    with f3:
        q = st.text_input("Search ID or Name", key="risk_search")
    with f4:
        sort_opt = st.selectbox(
            "Sort By",
            ["Attendance % (Lowest First)", "Attendance % (Highest First)", "CGPA (Lowest First)", "Student ID"],
        )

    df = risk_df.copy()
    if cat_opt == "All At-Risk (<75%)":
        df = df[df["attendance_percentage"] < 75.0]
    elif cat_opt == "Critical (<60%)":
        df = df[df["attendance_category"] == "Critical"]
    elif cat_opt == "Average (60-74.99%)":
        df = df[df["attendance_category"] == "Average"]

    if yr_opt != "All":
        yr_num = {v: k for k, v in YEAR_LABELS.items()}[yr_opt]
        df = df[df["year"] == yr_num]

    if q.strip():
        ql = q.strip().lower()
        df = df[
            df["student_id"].str.lower().str.contains(ql, na=False)
            | df["student_name"].str.lower().str.contains(ql, na=False)
        ]

    if sort_opt == "Attendance % (Lowest First)":
        df = df.sort_values("attendance_percentage", ascending=True)
    elif sort_opt == "Attendance % (Highest First)":
        df = df.sort_values("attendance_percentage", ascending=False)
    elif sort_opt == "CGPA (Lowest First)":
        df = df.sort_values("cgpa", ascending=True)
    else:
        df = df.sort_values("student_id", ascending=True)

    st.caption(f"Displaying {len(df)} students")
    show_cols = [
        "student_id", "student_name", "year", "attendance_percentage",
        "risk_category", "cgpa", "risk_probability", "recommended_action",
    ]
    st.dataframe(
        df[show_cols],
        hide_index=True,
        column_config={
            "student_id": "Student ID",
            "student_name": "Student Name",
            "year": "Year",
            "attendance_percentage": st.column_config.ProgressColumn("Attendance %", min_value=0, max_value=100, format="%.1f%%"),
            "risk_category": "Risk Category",
            "cgpa": st.column_config.NumberColumn("CGPA", format="%.2f"),
            "risk_probability": st.column_config.NumberColumn("ML Risk Prob", format="%.2f"),
            "recommended_action": "Recommended Action",
        },
    )

    st.download_button(
        "Download Filtered Risk List (CSV)",
        df[show_cols].to_csv(index=False).encode("utf-8"),
        "filtered_at_risk_students.csv",
        "text/csv",
    )


# ----------------------------------------------------------------------
# Page 6: Attendance Trend Analysis
# ----------------------------------------------------------------------
def render_trend_analytics(state: Dict[str, Any], theme: Dict[str, str]) -> None:
    render_page_header(
        "Attendance Trend Analytics",
        "Daily, weekly, monthly, year-wise, weekday, and factor-level attendance insights",
        state["dataset_source"],
    )

    attendance_df = state["attendance_df"]
    summary_df = state["summary_df"]
    if attendance_df.empty:
        st.info("No attendance records available for trend analysis.")
        return

    daily_df = compute_daily_trends(attendance_df)
    weekly_df = compute_weekly_trends(attendance_df)
    monthly_df = compute_monthly_trends(attendance_df)
    year_df = compute_year_wise_stats(summary_df, attendance_df)
    dow_df = compute_day_of_week_stats(attendance_df)
    growth = compute_growth_or_decline_summary(daily_df)
    factors_df = compute_factor_comparisons(summary_df)

    # Growth / Decline Summary Cards
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        dir_color = "#10B981" if growth["direction"] == "Improving" else ("#EF4444" if growth["direction"] == "Declining" else "#2563EB")
        render_kpi_card("Overall Trajectory", growth["direction"], f"Half-period delta: {growth['half_split_delta']:+.2f}%", dir_color)
    with c2:
        render_kpi_card("Recent 14-Day Shift", f"{growth['recent_14d_delta']:+.2f}%", "Last 14d vs prior 14d", "#0EA5E9")
    with c3:
        render_kpi_card("Peak Attendance Day", f"{growth['peak_pct']:.1f}%", growth["peak_date"], "#10B981")
    with c4:
        render_kpi_card("Lowest Attendance Day", f"{growth['lowest_pct']:.1f}%", growth["lowest_date"], "#F59E0B")

    st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)

    # Daily Trend
    fig_daily = go.Figure()
    fig_daily.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["attendance_pct"],
            mode="lines",
            name="Daily Attendance %",
            line=dict(color="rgba(59, 130, 246, 0.45)", width=1.6),
        )
    )
    fig_daily.add_trace(
        go.Scatter(
            x=daily_df["date"],
            y=daily_df["rolling_7d_pct"],
            mode="lines",
            name="7-Day Moving Average",
            line=dict(color="#2563EB", width=3),
        )
    )
    fig_daily.add_hline(y=75.0, line_dash="dash", line_color="#EF4444")
    fig_daily.update_layout(title="Daily Attendance Rate & 7-Day Rolling Average", yaxis_title="Attendance (%)")
    st.plotly_chart(style_plotly_figure(fig_daily, theme, 360), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        fig_wk = px.line(
            weekly_df,
            x="week_label",
            y="attendance_pct",
            markers=True,
            hover_data=["present", "absent", "wow_change_pct"],
            title="Weekly Attendance Analysis (%)",
            labels={"week_label": "Week", "attendance_pct": "Attendance (%)"},
        )
        fig_wk.update_traces(line_color="#0EA5E9", line_width=2.5)
        st.plotly_chart(style_plotly_figure(fig_wk, theme, 350), width="stretch")

    with col2:
        fig_mo = px.bar(
            monthly_df,
            x="month_label",
            y="attendance_pct",
            text=monthly_df["attendance_pct"].apply(lambda v: f"{v:.1f}%"),
            hover_data=["present", "absent", "mom_change_pct"],
            title="Monthly Attendance Comparison",
            labels={"month_label": "Month", "attendance_pct": "Attendance (%)"},
        )
        fig_mo.update_traces(marker_color="#2563EB", textposition="outside")
        fig_mo.update_yaxes(range=[0, 105])
        st.plotly_chart(style_plotly_figure(fig_mo, theme, 350), width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        fig_dow = px.bar(
            dow_df,
            x="day_of_week",
            y="attendance_pct",
            text=dow_df["attendance_pct"].apply(lambda v: f"{v:.1f}%"),
            title="Day-of-Week Attendance Pattern",
            labels={"day_of_week": "Weekday", "attendance_pct": "Attendance (%)"},
        )
        fig_dow.update_traces(marker_color="#6366F1", textposition="outside")
        fig_dow.update_yaxes(range=[0, 105])
        st.plotly_chart(style_plotly_figure(fig_dow, theme, 340), width="stretch")

    with col4:
        fig_yr_pa = go.Figure()
        fig_yr_pa.add_trace(go.Bar(name="Present", x=year_df["year_label"], y=year_df["present_records"], marker_color="#10B981"))
        fig_yr_pa.add_trace(go.Bar(name="Absent", x=year_df["year_label"], y=year_df["absent_records"], marker_color="#EF4444"))
        fig_yr_pa.update_layout(barmode="group", title="Year-wise Present vs Absent Volume", yaxis_title="Records")
        st.plotly_chart(style_plotly_figure(fig_yr_pa, theme, 340), width="stretch")

    st.subheader("Student Lifestyle & Institutional Factor Impact")
    col_f1, col_f2 = st.columns([1.3, 1])
    with col_f1:
        fig_fac = px.bar(
            factors_df,
            x="Segment",
            y="Avg Attendance (%)",
            color="Factor",
            text=factors_df["Avg Attendance (%)"].apply(lambda v: f"{v:.1f}%"),
            title="Average Attendance by Student Profile Factor",
        )
        fig_fac.update_traces(textposition="outside")
        fig_fac.update_yaxes(range=[0, 105])
        st.plotly_chart(style_plotly_figure(fig_fac, theme, 340), width="stretch")
    with col_f2:
        st.dataframe(factors_df, hide_index=True)


# ----------------------------------------------------------------------
# Page 7: AI Recommendation Engine
# ----------------------------------------------------------------------
def render_recommendations_page(state: Dict[str, Any]) -> None:
    render_page_header(
        "AI Recommendation Engine",
        "Personalized, data-driven intervention guidance grounded in attendance, CGPA, commute, and schedule",
        state["dataset_source"],
    )

    risk_df = state["risk_df"]
    if risk_df.empty:
        st.info("No student records available.")
        return

    prio_counts = risk_df["intervention_priority"].value_counts().to_dict()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Urgent Priority", f"{prio_counts.get('Urgent', 0)}", "Critical (<60%)", "#EF4444")
    with c2:
        render_kpi_card("High Priority", f"{prio_counts.get('High', 0)}", "Below 75% or steep drop", "#F59E0B")
    with c3:
        render_kpi_card("Moderate Priority", f"{prio_counts.get('Moderate', 0)}", "CGPA / commute / streak alerts", "#3B82F6")
    with c4:
        render_kpi_card("Low Priority", f"{prio_counts.get('Low', 0)}", "On track", "#10B981")

    st.markdown("<div style='height:0.75rem;'></div>", unsafe_allow_html=True)

    sorted_df = risk_df.sort_values(["attendance_percentage", "cgpa"], ascending=[True, True])
    options = {
        f"[{r['intervention_priority']}] {r['student_id']} — {r['student_name']} ({r['attendance_percentage']:.1f}%)": r["student_id"]
        for _, r in sorted_df.iterrows()
    }
    sel_lbl = st.selectbox("Select Student for Personalized Action Plan", list(options.keys()))
    sid = options[sel_lbl]
    row = sorted_df[sorted_df["student_id"] == sid].iloc[0]

    prob = float(row["risk_probability"]) if pd.notna(row.get("risk_probability")) else None
    rec_bundle = generate_student_recommendations(row, ml_risk_prob=prob)

    col_prof, col_recs = st.columns([1, 1.8])
    with col_prof:
        st.markdown(
            f"""
            <div class="info-card">
                <h4 style="margin-top:0;">{row['student_name']} ({row['student_id']})</h4>
                <p><b>Year:</b> {YEAR_LABELS.get(int(row['year']), row['year'])}<br/>
                <b>Attendance:</b> {row['attendance_percentage']:.2f}% ({int(row['present_days'])}/{int(row['total_working_days'])} days)<br/>
                <b>Recent 14-Day Trend:</b> {row['attendance_trend_delta']:+.1f}%<br/>
                <b>Max Absence Streak:</b> {int(row['max_absence_streak'])} days<br/>
                <b>CGPA:</b> {row['cgpa']:.2f}<br/>
                <b>Distance from Campus:</b> {row['distance_from_campus']:.1f} km<br/>
                <b>Hostel:</b> {row['hostel_status']} | <b>Part-Time Job:</b> {row['part_time_job']}<br/>
                <b>Extracurriculars:</b> {row['extracurricular_activities']}<br/>
                <b>ML Risk Probability:</b> {f'{prob*100:.1f}%' if prob is not None else 'N/A'}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_recs:
        sev_colors = {
            "Urgent": "#EF4444",
            "High": "#F59E0B",
            "Moderate": "#3B82F6",
            "Low": "#10B981",
            "Positive": "#10B981",
        }
        st.subheader(f"Personalized Action Plan (Overall Priority: {rec_bundle['priority']})")
        for rec in rec_bundle["recommendations"]:
            clr = sev_colors.get(rec["severity"], "#2563EB")
            st.markdown(
                f"""
                <div class="rec-card" style="--rec-color: {clr};">
                    <div class="rec-title">
                        <span class="badge" style="background:{clr}22; color:{clr};">{rec['severity']} · {rec['category']}</span>
                        {rec['title']}
                    </div>
                    <div class="rec-detail">{rec['detail']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ----------------------------------------------------------------------
# Page 8: Reports & Exports
# ----------------------------------------------------------------------
def render_reports_page(manager: AttendanceManager, state: Dict[str, Any]) -> None:
    render_page_header(
        "Reports & Exports Center",
        "Generate and download executive CSV and PDF reports with charts and tables",
        state["dataset_source"],
    )

    summary_df = state["summary_df"]
    attendance_df = state["attendance_df"]
    risk_df = state["risk_df"]
    model_bundle = state["model_bundle"]
    dataset_source = state["dataset_source"]

    kpis = compute_dashboard_kpis(summary_df, attendance_df)
    monthly_df = compute_monthly_trends(attendance_df)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 1. Overall Attendance Report")
        st.caption("Executive institutional metrics, distribution chart, monthly trend, and student roster.")
        ov_csv, ov_csv_name = generate_overall_csv(summary_df)
        ov_pdf, ov_pdf_name = generate_overall_pdf(summary_df, kpis, monthly_df, dataset_source)
        b1, b2 = st.columns(2)
        with b1:
            st.download_button("Download Overall CSV", ov_csv, ov_csv_name, "text/csv", width="stretch")
        with b2:
            st.download_button("Download Overall PDF", ov_pdf, ov_pdf_name, "application/pdf", width="stretch")

        st.divider()
        st.markdown("### 3. At-Risk Student Report")
        st.caption("Students below 75% attendance with risk classification, CGPA, and recommended actions.")
        ar_csv, ar_csv_name = generate_at_risk_csv(risk_df)
        ar_pdf, ar_pdf_name = generate_at_risk_pdf(risk_df, dataset_source)
        b3, b4 = st.columns(2)
        with b3:
            st.download_button("Download At-Risk CSV", ar_csv, ar_csv_name, "text/csv", width="stretch")
        with b4:
            st.download_button("Download At-Risk PDF", ar_pdf, ar_pdf_name, "application/pdf", width="stretch")

        st.divider()
        st.markdown("### 5. Machine Learning Evaluation Report")
        st.caption("Leakage-free split details, accuracy/precision/recall/F1, confusion matrix, and feature importance.")
        if model_bundle is not None:
            ml_csv, ml_csv_name = generate_ml_eval_csv(model_bundle)
            ml_pdf, ml_pdf_name = generate_ml_eval_pdf(model_bundle, dataset_source)
            b5, b6 = st.columns(2)
            with b5:
                st.download_button("Download ML Eval CSV", ml_csv, ml_csv_name, "text/csv", width="stretch")
            with b6:
                st.download_button("Download ML Eval PDF", ml_pdf, ml_pdf_name, "application/pdf", width="stretch")
        else:
            st.info("Train the Random Forest model first to export ML Evaluation reports.")

    with col2:
        st.markdown("### 2. Individual Student Report")
        st.caption("Detailed student profile, cumulative trajectory chart, AI recommendations, and attendance log.")
        if not risk_df.empty:
            stu_opts = {
                f"{r['student_id']} — {r['student_name']} ({r['attendance_percentage']:.1f}%)": r["student_id"]
                for _, r in risk_df.iterrows()
            }
            rep_stu_lbl = st.selectbox("Select Student for Report", list(stu_opts.keys()))
            rep_sid = stu_opts[rep_stu_lbl]
            stu_row = risk_df[risk_df["student_id"] == rep_sid].iloc[0]
            hist_df = manager.get_student_attendance_history(rep_sid)
            prob = float(stu_row["risk_probability"]) if pd.notna(stu_row.get("risk_probability")) else None
            pred_cat = str(stu_row["predicted_category"]) if pd.notna(stu_row.get("predicted_category")) else None

            ind_csv, ind_csv_name = generate_individual_csv(stu_row, hist_df)
            ind_pdf, ind_pdf_name = generate_individual_pdf(
                stu_row, hist_df, dataset_source, ml_risk_prob=prob, ml_pred_cat=pred_cat
            )
            bi1, bi2 = st.columns(2)
            with bi1:
                st.download_button("Download Student CSV", ind_csv, ind_csv_name, "text/csv", width="stretch")
            with bi2:
                st.download_button("Download Student PDF", ind_pdf, ind_pdf_name, "application/pdf", width="stretch")

        st.divider()
        st.markdown("### 4. Monthly Attendance Report")
        st.caption("Month-by-month attendance rates, present/absent counts, and month-over-month deltas.")
        mo_csv, mo_csv_name = generate_monthly_csv(monthly_df)
        mo_pdf, mo_pdf_name = generate_monthly_pdf(monthly_df, dataset_source)
        bm1, bm2 = st.columns(2)
        with bm1:
            st.download_button("Download Monthly CSV", mo_csv, mo_csv_name, "text/csv", width="stretch")
        with bm2:
            st.download_button("Download Monthly PDF", mo_pdf, mo_pdf_name, "application/pdf", width="stretch")


# ----------------------------------------------------------------------
# Application Entrypoint & Sidebar
# ----------------------------------------------------------------------
def main() -> None:
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "Light"

    manager = get_manager()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.25rem 0 0.75rem 0; border-bottom: 1px solid #1E293B; margin-bottom: 0.75rem;">
                <div style="font-size: 1.08rem; font-weight: 700; color: #F8FAFC;">AI Attendance Analyzer</div>
                <div style="font-size: 0.75rem; color: #94A3B8;">{INTERNSHIP_INFO['company']} · {INTERNSHIP_INFO['task_id']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_pages = [
            "Overview Dashboard",
            "Student Management",
            "Attendance Tracking",
            "ML Risk Prediction",
            "At-Risk Students",
            "Trend Analytics",
            "AI Recommendations",
            "Reports & Exports",
        ]
        selected_page = st.radio("Navigation", nav_pages, label_visibility="collapsed")

        st.markdown("<hr style='border-color:#1E293B; margin: 0.9rem 0;'>", unsafe_allow_html=True)

        theme_choice = st.radio(
            "Appearance Mode",
            ["Light", "Dark"],
            index=0 if st.session_state["theme_mode"] == "Light" else 1,
            horizontal=True,
        )
        st.session_state["theme_mode"] = theme_choice

        st.markdown("<hr style='border-color:#1E293B; margin: 0.9rem 0;'>", unsafe_allow_html=True)
        with st.expander("Dataset Controls", expanded=False):
            st.caption("Reset database to the reproducible 320-student / 90-day synthetic dataset.")
            if st.button("Reset to Sample Dataset", width="stretch"):
                n_stu, n_att = manager.reset_to_sample_dataset()
                train_and_evaluate_model(manager.get_all_students(), manager.get_all_attendance())
                st.success(f"Loaded {n_stu} students and {n_att} records.")
                st.rerun()

        st.markdown(
            f"""
            <div style="font-size: 0.72rem; color: #94A3B8; margin-top: 1rem; line-height: 1.45;">
                <b>Internship:</b> {INTERNSHIP_INFO['internship']}<br/>
                <b>Student Code:</b> {INTERNSHIP_INFO['student_code']}<br/>
                <b>Domain:</b> {INTERNSHIP_INFO['domain']}
            </div>
            """,
            unsafe_allow_html=True,
        )

    theme = inject_custom_css(st.session_state["theme_mode"])
    state = load_app_state(manager)

    if selected_page == "Overview Dashboard":
        render_dashboard(state, theme)
    elif selected_page == "Student Management":
        render_student_management(manager, state)
    elif selected_page == "Attendance Tracking":
        render_attendance_tracking(manager, state, theme)
    elif selected_page == "ML Risk Prediction":
        render_ml_module(manager, state, theme)
    elif selected_page == "At-Risk Students":
        render_at_risk_page(state)
    elif selected_page == "Trend Analytics":
        render_trend_analytics(state, theme)
    elif selected_page == "AI Recommendations":
        render_recommendations_page(state)
    elif selected_page == "Reports & Exports":
        render_reports_page(manager, state)


if __name__ == "__main__":
    main()
