"""Professional CSV and PDF report generator using ReportLab, Matplotlib, and Seaborn."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import (
    CATEGORY_COLORS,
    CATEGORY_ORDER,
    CHARTS_DIR,
    INTERNSHIP_INFO,
    REPORTS_DIR,
    ensure_directories,
)
from src.recommendation import generate_student_recommendations


def _get_styles() -> Dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=18,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            textColor=colors.HexColor("#475569"),
            spaceAfter=8,
        ),
        "h2": ParagraphStyle(
            "SectionH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            textColor=colors.HexColor("#1E3A8A"),
            spaceBefore=10,
            spaceAfter=6,
        ),
        "body": ParagraphStyle(
            "BodyTextCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=5,
        ),
        "small": ParagraphStyle(
            "SmallText",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.5,
            textColor=colors.HexColor("#475569"),
        ),
    }


def _styled_table(
    data: List[List[Any]],
    col_widths: Optional[List[float]] = None,
    header_bg: str = "#1E3A8A",
) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("ALIGN", (0, 0), (-1, 0), "LEFT"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 1), (-1, -1), 8),
                ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#0F172A")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def _build_pdf_header(
    elements: List[Any],
    styles: Dict[str, ParagraphStyle],
    report_title: str,
    dataset_source: str,
) -> None:
    elements.append(Paragraph(INTERNSHIP_INFO["project_name"], styles["title"]))
    meta_line = (
        f"<b>{report_title}</b> &nbsp;|&nbsp; "
        f"Company: {INTERNSHIP_INFO['company']} &nbsp;|&nbsp; "
        f"Task ID: {INTERNSHIP_INFO['task_id']} &nbsp;|&nbsp; "
        f"Student Code: {INTERNSHIP_INFO['student_code']}<br/>"
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp; "
        f"Data Source: {dataset_source}"
    )
    elements.append(Paragraph(meta_line, styles["subtitle"]))
    elements.append(HRFlowable(width="100%", thickness=1.2, color=colors.HexColor("#1E3A8A")))
    elements.append(Spacer(1, 10))


def _render_pdf_bytes(elements: List[Any], output_filename: str) -> Tuple[bytes, str]:
    ensure_directories()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=0.55 * inch,
        rightMargin=0.55 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.55 * inch,
        title=output_filename,
    )
    doc.build(elements)
    pdf_bytes = buffer.getvalue()
    buffer.close()

    # Persist latest copy in outputs/reports/
    out_path = REPORTS_DIR / output_filename
    out_path.write_bytes(pdf_bytes)
    return pdf_bytes, output_filename


# ----------------------------------------------------------------------
# Matplotlib / Seaborn Chart Savers for PDF Embedding
# ----------------------------------------------------------------------
def _save_category_bar_chart(kpis: Dict[str, Any], filename: str) -> Path:
    ensure_directories()
    dist_df = kpis["category_distribution"]
    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=160)
    bar_colors = [CATEGORY_COLORS.get(c, "#3B82F6") for c in dist_df["Category"]]
    bars = ax.bar(dist_df["Category"], dist_df["Count"], color=bar_colors, width=0.55)
    ax.set_title("Attendance Category Distribution", fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_ylabel("Number of Students", fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, pct in zip(bars, dist_df["Percentage"]):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + max(1, dist_df["Count"].max() * 0.02),
            f"{int(h)} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#1E293B",
        )
    ax.set_ylim(0, max(5, dist_df["Count"].max() * 1.18))
    plt.tight_layout()
    path = CHARTS_DIR / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_monthly_trend_chart(monthly_df: pd.DataFrame, filename: str) -> Optional[Path]:
    if monthly_df.empty:
        return None
    ensure_directories()
    fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=160)
    ax.plot(
        monthly_df["month_label"],
        monthly_df["attendance_pct"],
        marker="o",
        linewidth=2.3,
        color="#2563EB",
    )
    ax.fill_between(
        monthly_df["month_label"],
        monthly_df["attendance_pct"],
        alpha=0.12,
        color="#2563EB",
    )
    ax.axhline(75.0, color="#EF4444", linestyle="--", linewidth=1.1, label="75% Threshold")
    for x, y in zip(monthly_df["month_label"], monthly_df["attendance_pct"]):
        ax.text(x, y + 1.2, f"{y:.1f}%", ha="center", fontsize=8, color="#1E293B")
    ax.set_title("Monthly Attendance Rate Trend (%)", fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_ylabel("Attendance (%)", fontsize=9)
    ax.set_ylim(max(0, monthly_df["attendance_pct"].min() - 10), 102)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8)
    plt.tight_layout()
    path = CHARTS_DIR / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_student_history_chart(history_df: pd.DataFrame, student_name: str, filename: str) -> Optional[Path]:
    if history_df.empty:
        return None
    ensure_directories()
    df = history_df.sort_values("date").copy()
    df["cum_pct"] = ((df["status"] == "Present").cumsum() / np.arange(1, len(df) + 1)) * 100.0

    fig, ax = plt.subplots(figsize=(6.4, 2.6), dpi=160)
    ax.plot(pd.to_datetime(df["date"]), df["cum_pct"], color="#1D4ED8", linewidth=2.0, label="Cumulative %")
    ax.axhline(75.0, color="#EF4444", linestyle="--", linewidth=1.0, label="75% Min Target")
    ax.axhline(90.0, color="#10B981", linestyle=":", linewidth=1.0, label="90% Excellent")
    ax.set_title(f"Cumulative Attendance Trajectory — {student_name}", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Attendance (%)", fontsize=9)
    ax.set_ylim(0, 105)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    plt.xticks(rotation=25, fontsize=8)
    plt.tight_layout()
    path = CHARTS_DIR / filename
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def save_ml_evaluation_charts(model_bundle: Dict[str, Any]) -> Tuple[Path, Path]:
    """Generate Confusion Matrix and Feature Importance charts with Seaborn/Matplotlib."""
    ensure_directories()
    metrics = model_bundle["metrics"]
    labels = metrics["labels"]
    cm = np.array(metrics["confusion_matrix"])

    # Confusion Matrix
    fig1, ax1 = plt.subplots(figsize=(5.4, 3.8), dpi=160)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=ax1,
    )
    ax1.set_title("Confusion Matrix (Test Set)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Predicted Category", fontsize=9)
    ax1.set_ylabel("Actual Category", fontsize=9)
    plt.tight_layout()
    cm_path = CHARTS_DIR / "ml_confusion_matrix.png"
    fig1.savefig(cm_path, bbox_inches="tight")
    plt.close(fig1)

    # Feature Importance
    fi_df = metrics["feature_importance_df"].head(10).sort_values("importance", ascending=True)
    fig2, ax2 = plt.subplots(figsize=(6.2, 3.8), dpi=160)
    ax2.barh(fi_df["feature_name"], fi_df["importance"], color="#2563EB")
    ax2.set_title("Random Forest Feature Importance", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Relative Importance", fontsize=9)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    for idx, val in enumerate(fi_df["importance"]):
        ax2.text(val + 0.004, idx, f"{val:.3f}", va="center", fontsize=8)
    ax2.set_xlim(0, max(0.1, fi_df["importance"].max() * 1.18))
    plt.tight_layout()
    fi_path = CHARTS_DIR / "ml_feature_importance.png"
    fig2.savefig(fi_path, bbox_inches="tight")
    plt.close(fig2)

    return cm_path, fi_path


# ----------------------------------------------------------------------
# 1. Overall Attendance Report
# ----------------------------------------------------------------------
def generate_overall_csv(summary_df: pd.DataFrame) -> Tuple[bytes, str]:
    cols = [
        "student_id", "student_name", "year", "cgpa", "distance_from_campus",
        "hostel_status", "part_time_job", "extracurricular_activities",
        "present_days", "absent_days", "total_working_days",
        "attendance_percentage", "attendance_category",
    ]
    export_df = summary_df[[c for c in cols if c in summary_df.columns]].copy()
    return export_df.to_csv(index=False).encode("utf-8"), "overall_attendance_report.csv"


def generate_overall_pdf(
    summary_df: pd.DataFrame,
    kpis: Dict[str, Any],
    monthly_df: pd.DataFrame,
    dataset_source: str,
) -> Tuple[bytes, str]:
    styles = _get_styles()
    elements: List[Any] = []
    _build_pdf_header(elements, styles, "Overall Institutional Attendance Report", dataset_source)

    elements.append(Paragraph("Executive Summary", styles["h2"]))
    summary_rows = [
        ["Metric", "Value", "Metric", "Value"],
        ["Total Students", str(kpis["total_students"]), "Total Attendance Records", f"{kpis['total_records']:,}"],
        ["Average Attendance", f"{kpis['average_attendance']:.2f}%", "Overall Present Rate", f"{kpis['overall_present_rate']:.2f}%"],
        ["Excellent (>=90%)", str(kpis["students_excellent"]), "Good (75% - 89.99%)", str(kpis["students_good"])],
        ["Average (60% - 74.99%)", str(kpis["students_average"]), "Critical (<60%)", str(kpis["students_critical"])],
    ]
    elements.append(_styled_table(summary_rows, col_widths=[1.7 * inch, 1.5 * inch, 1.8 * inch, 1.5 * inch]))
    elements.append(Spacer(1, 10))

    dist_chart = _save_category_bar_chart(kpis, "report_overall_dist.png")
    elements.append(Image(str(dist_chart), width=6.2 * inch, height=2.65 * inch))
    elements.append(Spacer(1, 8))

    trend_chart = _save_monthly_trend_chart(monthly_df, "report_overall_monthly.png")
    if trend_chart is not None:
        elements.append(Image(str(trend_chart), width=6.2 * inch, height=2.65 * inch))
        elements.append(Spacer(1, 10))

    elements.append(Paragraph("Student Attendance Roster (Top 40 Sorted by Attendance %)", styles["h2"]))
    sorted_df = summary_df.sort_values("attendance_percentage", ascending=False).head(40)
    table_data = [["ID", "Name", "Yr", "CGPA", "Present", "Days", "Att %", "Category"]]
    for _, r in sorted_df.iterrows():
        table_data.append(
            [
                str(r["student_id"]),
                str(r["student_name"])[:24],
                str(r["year"]),
                f"{r['cgpa']:.2f}",
                str(r["present_days"]),
                str(r["total_working_days"]),
                f"{r['attendance_percentage']:.1f}%",
                str(r["attendance_category"]),
            ]
        )
    elements.append(
        _styled_table(
            table_data,
            col_widths=[0.8 * inch, 1.65 * inch, 0.38 * inch, 0.58 * inch, 0.62 * inch, 0.55 * inch, 0.72 * inch, 0.9 * inch],
        )
    )
    return _render_pdf_bytes(elements, "overall_attendance_report.pdf")


# ----------------------------------------------------------------------
# 2. Individual Student Report
# ----------------------------------------------------------------------
def generate_individual_csv(
    student_row: pd.Series, history_df: pd.DataFrame
) -> Tuple[bytes, str]:
    sid = str(student_row["student_id"])
    df = history_df.copy()
    df.insert(0, "student_id", sid)
    df.insert(1, "student_name", str(student_row["student_name"]))
    return df.to_csv(index=False).encode("utf-8"), f"student_{sid}_report.csv"


def generate_individual_pdf(
    student_row: pd.Series,
    history_df: pd.DataFrame,
    dataset_source: str,
    ml_risk_prob: Optional[float] = None,
    ml_pred_cat: Optional[str] = None,
) -> Tuple[bytes, str]:
    styles = _get_styles()
    sid = str(student_row["student_id"])
    sname = str(student_row["student_name"])
    elements: List[Any] = []
    _build_pdf_header(elements, styles, f"Individual Student Report — {sid} ({sname})", dataset_source)

    elements.append(Paragraph("Student Profile & Attendance Summary", styles["h2"]))
    profile_rows = [
        ["Attribute", "Value", "Attribute", "Value"],
        ["Student ID", sid, "Student Name", sname],
        ["Academic Year", f"Year {int(student_row['year'])}", "CGPA", f"{float(student_row['cgpa']):.2f}"],
        ["Distance from Campus", f"{float(student_row['distance_from_campus']):.1f} km", "Hostel Status", str(student_row["hostel_status"])],
        ["Part-Time Job", str(student_row["part_time_job"]), "Extracurriculars", str(student_row["extracurricular_activities"])],
        ["Present / Working Days", f"{int(student_row['present_days'])} / {int(student_row['total_working_days'])}", "Attendance %", f"{float(student_row['attendance_percentage']):.2f}%"],
        ["Attendance Category", str(student_row["attendance_category"]), "Recent 14-Day %", f"{float(student_row['recent_14d_pct']):.2f}%"],
    ]
    if ml_pred_cat is not None and ml_risk_prob is not None:
        profile_rows.append(
            ["ML Predicted Category", str(ml_pred_cat), "ML At-Risk Probability", f"{ml_risk_prob * 100:.1f}%"]
        )
    elements.append(_styled_table(profile_rows, col_widths=[1.65 * inch, 1.65 * inch, 1.65 * inch, 1.65 * inch]))
    elements.append(Spacer(1, 10))

    chart_path = _save_student_history_chart(history_df, sname, f"student_{sid}_traj.png")
    if chart_path is not None:
        elements.append(Image(str(chart_path), width=6.2 * inch, height=2.5 * inch))
        elements.append(Spacer(1, 10))

    rec_bundle = generate_student_recommendations(student_row, ml_risk_prob=ml_risk_prob)
    elements.append(Paragraph(f"AI Personalized Recommendations (Priority: {rec_bundle['priority']})", styles["h2"]))
    for rec in rec_bundle["recommendations"]:
        elements.append(
            Paragraph(
                f"<b>[{rec['severity']}] {rec['title']}:</b> {rec['detail']}",
                styles["body"],
            )
        )
    elements.append(Spacer(1, 8))

    elements.append(Paragraph("Recent Attendance Log (Latest 25 Entries)", styles["h2"]))
    log_rows = [["Date", "Status"]]
    for _, r in history_df.head(25).iterrows():
        log_rows.append([str(r["date"]), str(r["status"])])
    if len(log_rows) == 1:
        log_rows.append(["No records", "-"])
    elements.append(_styled_table(log_rows, col_widths=[2.5 * inch, 2.5 * inch]))

    return _render_pdf_bytes(elements, f"student_{sid}_report.pdf")


# ----------------------------------------------------------------------
# 3. At-Risk Student Report
# ----------------------------------------------------------------------
def generate_at_risk_csv(risk_df: pd.DataFrame) -> Tuple[bytes, str]:
    at_risk = risk_df[risk_df["attendance_percentage"] < 75.0].sort_values("attendance_percentage")
    cols = [
        "student_id", "student_name", "year", "attendance_percentage",
        "risk_category", "risk_level", "cgpa", "distance_from_campus",
        "part_time_job", "intervention_priority", "recommended_action",
    ]
    export_df = at_risk[[c for c in cols if c in at_risk.columns]].copy()
    return export_df.to_csv(index=False).encode("utf-8"), "at_risk_students_report.csv"


def generate_at_risk_pdf(risk_df: pd.DataFrame, dataset_source: str) -> Tuple[bytes, str]:
    styles = _get_styles()
    at_risk = risk_df[risk_df["attendance_percentage"] < 75.0].sort_values("attendance_percentage")
    crit_count = int((at_risk["attendance_percentage"] < 60.0).sum())
    avg_count = int((at_risk["attendance_percentage"] >= 60.0).sum())

    elements: List[Any] = []
    _build_pdf_header(elements, styles, "At-Risk Student Intervention Report", dataset_source)

    elements.append(Paragraph("Risk Cohort Overview", styles["h2"]))
    overview = [
        ["Metric", "Value"],
        ["Total At-Risk Students (<75%)", str(len(at_risk))],
        ["Critical Risk (<60%)", str(crit_count)],
        ["Moderate Risk / Average (60% - 74.99%)", str(avg_count)],
        ["Mean Attendance of At-Risk Cohort", f"{at_risk['attendance_percentage'].mean():.2f}%" if not at_risk.empty else "0.00%"],
        ["Mean CGPA of At-Risk Cohort", f"{at_risk['cgpa'].mean():.2f}" if not at_risk.empty else "0.00"],
    ]
    elements.append(_styled_table(overview, col_widths=[3.4 * inch, 2.5 * inch]))
    elements.append(Spacer(1, 10))

    elements.append(Paragraph("At-Risk Student Action Register", styles["h2"]))
    rows = [["ID", "Name", "Att %", "Risk Category", "CGPA", "Recommended Action"]]
    for _, r in at_risk.head(60).iterrows():
        rows.append(
            [
                str(r["student_id"]),
                str(r["student_name"])[:18],
                f"{r['attendance_percentage']:.1f}%",
                str(r["risk_category"]),
                f"{r['cgpa']:.2f}",
                str(r["recommended_action"])[:58],
            ]
        )
    if len(rows) == 1:
        rows.append(["-", "No students currently below 75%", "-", "-", "-", "-"])
    elements.append(
        _styled_table(
            rows,
            col_widths=[0.75 * inch, 1.25 * inch, 0.6 * inch, 0.9 * inch, 0.55 * inch, 2.55 * inch],
            header_bg="#991B1B",
        )
    )
    return _render_pdf_bytes(elements, "at_risk_students_report.pdf")


# ----------------------------------------------------------------------
# 4. Monthly Attendance Report
# ----------------------------------------------------------------------
def generate_monthly_csv(monthly_df: pd.DataFrame) -> Tuple[bytes, str]:
    return monthly_df.to_csv(index=False).encode("utf-8"), "monthly_attendance_report.csv"


def generate_monthly_pdf(monthly_df: pd.DataFrame, dataset_source: str) -> Tuple[bytes, str]:
    styles = _get_styles()
    elements: List[Any] = []
    _build_pdf_header(elements, styles, "Monthly Attendance Analytics Report", dataset_source)

    chart = _save_monthly_trend_chart(monthly_df, "report_monthly_trend.png")
    if chart is not None:
        elements.append(Image(str(chart), width=6.2 * inch, height=2.65 * inch))
        elements.append(Spacer(1, 10))

    elements.append(Paragraph("Month-by-Month Breakdown", styles["h2"]))
    rows = [["Month", "Present", "Absent", "Total Records", "Attendance %", "MoM Change"]]
    for _, r in monthly_df.iterrows():
        rows.append(
            [
                str(r["month_label"]),
                f"{int(r['present']):,}",
                f"{int(r['absent']):,}",
                f"{int(r['total']):,}",
                f"{float(r['attendance_pct']):.2f}%",
                f"{float(r['mom_change_pct']):+.2f}%",
            ]
        )
    elements.append(
        _styled_table(rows, col_widths=[1.2 * inch, 1.0 * inch, 1.0 * inch, 1.15 * inch, 1.1 * inch, 1.05 * inch])
    )
    return _render_pdf_bytes(elements, "monthly_attendance_report.pdf")


# ----------------------------------------------------------------------
# 5. Machine Learning Evaluation Report
# ----------------------------------------------------------------------
def generate_ml_eval_csv(model_bundle: Dict[str, Any]) -> Tuple[bytes, str]:
    metrics = model_bundle["metrics"]
    summary = pd.DataFrame(
        [
            {"Metric": "Model Type", "Value": model_bundle["model_type"]},
            {"Metric": "Trained At", "Value": model_bundle["trained_at"]},
            {"Metric": "Train Samples", "Value": metrics["train_samples"]},
            {"Metric": "Test Samples", "Value": metrics["test_samples"]},
            {"Metric": "Multi-Class Accuracy", "Value": metrics["accuracy"]},
            {"Metric": "Weighted Precision", "Value": metrics["precision_weighted"]},
            {"Metric": "Weighted Recall", "Value": metrics["recall_weighted"]},
            {"Metric": "Weighted F1 Score", "Value": metrics["f1_weighted"]},
            {"Metric": "Binary At-Risk Accuracy", "Value": metrics["binary_risk_accuracy"]},
            {"Metric": "Binary At-Risk F1", "Value": metrics["binary_risk_f1"]},
        ]
    )
    report_df = metrics["classification_report_df"]
    fi_df = metrics["feature_importance_df"]
    csv_text = (
        "=== MODEL EVALUATION SUMMARY ===\n"
        + summary.to_csv(index=False)
        + "\n=== CLASSIFICATION REPORT ===\n"
        + report_df.to_csv(index=False)
        + "\n=== FEATURE IMPORTANCES ===\n"
        + fi_df.to_csv(index=False)
    )
    return csv_text.encode("utf-8"), "ml_evaluation_report.csv"


def generate_ml_eval_pdf(model_bundle: Dict[str, Any], dataset_source: str) -> Tuple[bytes, str]:
    styles = _get_styles()
    metrics = model_bundle["metrics"]
    split_meta = model_bundle["split_meta"]

    elements: List[Any] = []
    _build_pdf_header(elements, styles, "Machine Learning Model Evaluation Report", dataset_source)

    elements.append(Paragraph("Leakage-Free Temporal Validation Methodology", styles["h2"]))
    elements.append(
        Paragraph(
            f"The Random Forest Classifier was trained using a strictly chronological split: "
            f"<b>Observation Window</b> ({split_meta['obs_start']} to {split_meta['obs_end']}, "
            f"{split_meta['observation_days']} days) was used exclusively to compute historical features, "
            f"while <b>Future Prediction Window</b> ({split_meta['pred_start']} to {split_meta['pred_end']}, "
            f"{split_meta['prediction_days']} days) was used solely to generate future attendance targets.",
            styles["body"],
        )
    )

    eval_rows = [
        ["Evaluation Metric", "Score", "Evaluation Metric", "Score"],
        ["Multi-Class Accuracy", f"{metrics['accuracy'] * 100:.2f}%", "Binary At-Risk Accuracy", f"{metrics['binary_risk_accuracy'] * 100:.2f}%"],
        ["Weighted Precision", f"{metrics['precision_weighted']:.4f}", "Binary At-Risk Precision", f"{metrics['binary_risk_precision']:.4f}"],
        ["Weighted Recall", f"{metrics['recall_weighted']:.4f}", "Binary At-Risk Recall", f"{metrics['binary_risk_recall']:.4f}"],
        ["Weighted F1 Score", f"{metrics['f1_weighted']:.4f}", "Binary At-Risk F1 Score", f"{metrics['binary_risk_f1']:.4f}"],
        ["Train / Test Split", f"{metrics['train_samples']} / {metrics['test_samples']}", "Trained Timestamp", model_bundle["trained_at"]],
    ]
    elements.append(_styled_table(eval_rows, col_widths=[1.75 * inch, 1.45 * inch, 1.85 * inch, 1.45 * inch]))
    elements.append(Spacer(1, 10))

    elements.append(Paragraph("Per-Category Classification Report", styles["h2"]))
    rep_df = metrics["classification_report_df"]
    rep_rows = [list(rep_df.columns)] + [
        [str(r["Category"]), f"{r['Precision']:.4f}", f"{r['Recall']:.4f}", f"{r['F1-Score']:.4f}", str(r["Support"])]
        for _, r in rep_df.iterrows()
    ]
    elements.append(_styled_table(rep_rows, col_widths=[1.6 * inch, 1.2 * inch, 1.2 * inch, 1.2 * inch, 1.1 * inch]))
    elements.append(Spacer(1, 10))

    cm_path, fi_path = save_ml_evaluation_charts(model_bundle)
    elements.append(Image(str(cm_path), width=4.6 * inch, height=3.1 * inch))
    elements.append(Spacer(1, 6))
    elements.append(Image(str(fi_path), width=5.4 * inch, height=3.1 * inch))
    elements.append(Spacer(1, 8))

    elements.append(Paragraph("Model Assumptions & Limitations", styles["h2"]))
    for lim in model_bundle.get("limitations", []):
        elements.append(Paragraph(f"• {lim}", styles["body"]))

    return _render_pdf_bytes(elements, "ml_evaluation_report.pdf")
