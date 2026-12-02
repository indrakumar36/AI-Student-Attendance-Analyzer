# AI Student Attendance Analyzer

**Data Alcott Systems — Free Online AI & Data Science Internship**  
**Task ID:** `AI-LT-009` | **Student Code:** `DAS015038` | **Domain:** Learning & Training Platforms ML Analytics | **Type:** Remote

---

## 1. Project Introduction

**AI Student Attendance Analyzer** is an end-to-end, production-oriented educational analytics and machine learning web application built with Python, Streamlit, Scikit-learn, Plotly, and SQLite. It unifies daily attendance management, automated risk classification, leakage-free predictive modeling, personalized AI recommendations, and downloadable CSV/PDF executive reporting into a single cohesive platform.

---

## 2. Problem Statement

Educational institutions often track attendance in fragmented spreadsheets without real-time visibility into declining student engagement. By the time a student's attendance falls below the mandatory 75% threshold, academic intervention is frequently reactive and too late. Institutions need an automated system that:
- Tracks and validates daily attendance without duplicate records.
- Computes live attendance analytics across cohorts, academic years, and time periods.
- Forecasts future attendance risk early using historical behavioral patterns without data leakage.
- Delivers actionable, personalized intervention plans and formal audit-ready reports.

---

## 3. Project Objectives

- Monitor student attendance across cohorts with exact formula-based calculation:  
  `Attendance Percentage = (Present Days / Total Working Days) × 100`
- Identify students with poor or declining attendance (`Average` 60–74.99%, `Critical` <60%).
- Predict future attendance risk using a **Random Forest Classifier** trained on chronological splits.
- Analyze daily, weekly, monthly, year-wise, and day-of-week attendance patterns.
- Generate personalized, data-driven intervention recommendations.
- Visualize institutional metrics using interactive Plotly charts and Light/Dark enterprise UI themes.
- Export professional CSV and PDF reports with embedded statistical charts.

---

## 4. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend / Web App** | Streamlit (with custom Light/Dark enterprise CSS theme) |
| **Data Processing** | Python 3, Pandas, NumPy |
| **Machine Learning** | Scikit-learn (`RandomForestClassifier`, `SimpleImputer`, `Pipeline`), Joblib |
| **Visualizations** | Plotly, Matplotlib, Seaborn |
| **Database & Persistence** | SQLite (`database/attendance.db`) + synchronized CSV (`data/*.csv`) |
| **Report Generation** | ReportLab (PDF), Matplotlib/Seaborn (embedded charts), CSV exports |

---

## 5. Key Features

1. **Executive Dashboard**: Live KPIs (Total Students, Total Records, Average Attendance %, At-Risk, Good, Excellent counts) and 6 interactive Plotly visualizations.
2. **Student Management (CRUD)**: Add, search, filter (by Year and Category), edit, delete students, import custom CSV datasets (merge or replace), and export student rosters. Enforces input validation and duplicate Student ID prevention.
3. **Attendance Tracking System**: Single-student and batch-by-year attendance entry, strict duplicate `(student_id, date)` prevention, explicit record update mode, daily view, individual history, and live progress indicators.
4. **Machine Learning Risk Prediction**: Leakage-free Random Forest Classifier predicting future attendance category (`Excellent`, `Good`, `Average`, `Critical`) and binary risk (`Low Attendance Risk` vs `High Attendance Risk`), plus What-If Simulator, Confusion Matrix, Classification Report, and Feature Importance.
5. **At-Risk Student Assessment**: Automated tiering (`>=90%` Excellent, `75–89.99%` Good, `60–74.99%` Average, `<60%` Critical) with filtering, sorting, and recommended actions.
6. **Attendance Trend Analysis**: Daily (with 7-day moving average), Weekly (WoW delta), Monthly (MoM delta), Year-wise, Day-of-Week, Present vs Absent comparisons, and lifestyle factor breakdowns.
7. **AI Recommendation Engine**: Personalized guidance calculating exact consecutive classes needed to reach 75%, plus CGPA, commute distance, part-time job, and absence-streak interventions.
8. **Reports & Exports**: Downloadable CSV and PDF reports for Overall Attendance, Individual Student, At-Risk Students, Monthly Analytics, and ML Evaluation.

---

## 6. Project Architecture

```text
AI_Student_Attendance_Analyzer/
│
├── app.py                        # Main Streamlit application & multipage UI
├── config.py                     # Central paths, thresholds, palette, and metadata
├── requirements.txt              # Python package dependencies
├── README.md                     # Comprehensive project documentation
│
├── data/
│   ├── students.csv              # Synchronized student records CSV
│   └── attendance.csv            # Synchronized attendance logs CSV
│
├── database/
│   └── attendance.db             # Primary SQLite relational database
│
├── models/
│   └── attendance_model.pkl      # Joblib-serialized Random Forest pipeline & metrics
│
├── src/
│   ├── data_generator.py         # Reproducible synthetic dataset generator (seed=42)
│   ├── attendance_manager.py     # SQLite CRUD, validation, duplicate prevention & CSV sync
│   ├── preprocessing.py          # Leakage-free temporal feature engineering & summaries
│   ├── analytics.py              # KPI, daily/weekly/monthly/year/weekday aggregations
│   ├── model_training.py         # Random Forest training, evaluation & Joblib persistence
│   ├── prediction.py             # Batch and single-scenario ML inference
│   ├── risk_assessment.py        # Automated tier classification & action attachment
│   ├── recommendation.py         # Personalized intervention & recovery math engine
│   ├── report_generator.py       # ReportLab PDF & CSV generators with Matplotlib charts
│   └── ui_components.py          # Light/Dark CSS theme, KPI cards & Plotly styling
│
├── outputs/
│   ├── charts/                   # Generated high-DPI charts for PDF reports
│   └── reports/                  # Archived generated PDF reports
│
├── docs/
│   ├── Internship_Project_Report.md
│   └── GitHub_and_Demo_Script.md
│
├── tests/
│   └── test_suite.py             # End-to-end automated verification tests
│
└── screenshots/                  # Application screenshots for documentation
```

---

## 7. Machine Learning Methodology (Zero Data Leakage)

To avoid unrealistic accuracy caused by data leakage, the dataset is split **strictly chronologically**:
- **Observation Window (First 67% of working days, e.g., Days 1–60)**: Used exclusively to engineer historical behavioral features (`hist_attendance_pct`, `hist_present_days`, `hist_absent_days`, `hist_recent_14d_pct`, `hist_trend`, `hist_max_absence_streak`), combined with static student attributes (`year`, `cgpa`, `distance_from_campus`, `hostel_status`, `part_time_job`, `extracurricular_activities`).
- **Prediction Target Window (Final 33% of working days, e.g., Days 61–90)**: Used solely to compute the future attendance target (`Excellent`, `Good`, `Average`, `Critical`).
- **Pipeline & Evaluation**: An `sklearn.pipeline.Pipeline` applies `SimpleImputer(strategy="median")` followed by a `RandomForestClassifier` (`n_estimators=300`, `max_depth=6`, `min_samples_leaf=4`) on an 80/20 stratified train/test split (`random_state=42`).
- **Honest Limitations**: Predictions reflect probabilistic tendencies over a 30-day window; borderline students near 75% or 90% carry natural binomial variance, and unrecorded external events (sudden illness or personal emergencies) cannot be predicted from prior attendance alone.

---

## 8. Dataset Description

> **Important Notice**: The default preloaded dataset is a **reproducible synthetic sample dataset** (`RANDOM_SEED = 42`) created for demonstration and evaluation. It is explicitly labeled as synthetic inside the UI and reports, and users can upload real institutional CSV datasets at any time via **Student Management → Import / Export CSV**.

- **Students (`data/students.csv`)**: 320 unique students (`STU0001`–`STU0320`) across Academic Years 1–4 with CGPA, commute distance (km), hostel status, part-time job, and extracurricular participation.
- **Attendance (`data/attendance.csv`)**: 90 working days (weekdays) × 320 students = 28,800 attendance logs (`Present` / `Absent`).

---

## 9. Installation Instructions

```bash
# 1. Navigate to the project folder
cd AI_Student_Attendance_Analyzer

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install required dependencies
pip install -r requirements.txt
```

---

## 10. Execution Instructions

Run the automated test suite (optional verification):
```bash
python -m unittest tests/test_suite.py -v
```

Launch the Streamlit web application:
```bash
streamlit run app.py
```

On first launch, the application automatically initializes `database/attendance.db`, generates or loads the 320-student / 90-day dataset, and trains & saves `models/attendance_model.pkl`.

---

## 11. Screenshots

Application screenshots are stored in [`screenshots/`](screenshots/):
- `01_dashboard.png` — Executive Attendance Dashboard (Light Mode)
- `02_student_management.png` — Student Directory & CRUD
- `03_attendance_tracking.png` — Attendance Tracking & Individual History
- `04_ml_prediction.png` — Random Forest Evaluation & Risk Prediction
- `05_at_risk_and_dark_mode.png` — At-Risk Assessment & Dark Mode UI

---

## 12. Future Enhancements

- Biometric / RFID / QR-code classroom check-in API integration.
- Automated email/SMS alerts to faculty advisors and guardians when consecutive absences exceed threshold.
- Multi-semester longitudinal cohort tracking and cross-course subject-level granularity.
- SHAP-based per-student local explainability plots inside the ML Prediction view.
