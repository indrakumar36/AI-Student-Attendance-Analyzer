# Internship Project Report — AI Student Attendance Analyzer

**Organization:** Data Alcott Systems  
**Program:** Free Online AI & Data Science Internship (Remote)  
**Domain:** Learning & Training Platforms ML Analytics  
**Project Title:** AI Student Attendance Analyzer  
**Task ID:** `AI-LT-009` | **Student Code:** `DAS015038`  

---

## 1. Executive Summary
The **AI Student Attendance Analyzer** is an end-to-end data analytics and machine learning web application designed to help educational institutions monitor attendance compliance, detect early signs of disengagement, forecast future attendance risk, and deliver personalized academic interventions. Built using Python, Streamlit, Scikit-learn, Plotly, ReportLab, and SQLite, the system replaces static manual attendance tracking with an intelligent, audit-ready decision-support platform.

## 2. Problem Statement & Motivation
Institutional attendance tracking traditionally relies on disconnected spreadsheets that only flag low attendance after a student has already fallen below the mandatory 75% compliance threshold. Furthermore, naive ML models trained on contemporaneous attendance metrics suffer from severe data leakage. This project addresses both challenges by combining strict database integrity (duplicate prevention and persistent storage) with a **chronologically split Random Forest pipeline** that forecasts future risk strictly from prior observations.

## 3. System Architecture & Data Pipeline
The system follows a modular architecture separating persistence, preprocessing, analytics, ML modeling, risk/recommendation logic, reporting, and presentation:
- **Persistence Layer (`src/attendance_manager.py`)**: SQLite database (`database/attendance.db`) with foreign-key constraints, `UNIQUE(student_id, date)` duplicate prevention, input validation, CSV import/export, and automatic synchronization to `data/students.csv` and `data/attendance.csv`.
- **Synthetic Sample Generator (`src/data_generator.py`)**: Reproducible (`seed=42`) cohort of **320 students** across Years 1–4 and **90 working days** (**28,800 records**), incorporating realistic behavioral factors (CGPA, commute distance, hostel residency, part-time work, weekday effects, and absence streaks). Clearly labeled as synthetic sample data.
- **Analytics Engine (`src/analytics.py`)**: Computes live KPIs, daily trajectories with 7-day moving averages, weekly (WoW), monthly (MoM), year-wise, weekday, and student-factor comparisons.

## 4. Machine Learning Methodology & Evaluation
To ensure **zero data leakage**, the 90-day timeline is split chronologically:
- **Observation Window (Days 1–60)**: Extracts historical attendance percentage, present/absent day counts, recent 14-day attendance rate, trend delta, and maximum consecutive absence streak alongside student profile features (`year`, `cgpa`, `distance_from_campus`, `hostel_status`, `part_time_job`, `extracurricular_activities`).
- **Prediction Target Window (Days 61–90)**: Computes future attendance percentage and assigns target categories (`Excellent >=90%`, `Good 75–89.99%`, `Average 60–74.99%`, `Critical <60%`).
- **Model Pipeline**: `SimpleImputer(strategy="median")` + `RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=4)` evaluated on an 80/20 stratified train/test split and serialized via Joblib (`models/attendance_model.pkl`).
- **Observed Results & Limitations**: On the held-out test set (64 students), the model achieves **~65.6% multi-class accuracy** (with strong separation on `Critical` F1 = 0.88 and `Excellent` F1 = 0.81) and **~84% binary At-Risk (<75%) classification accuracy**. Adjacent boundary overlap between `Good` and `Excellent` reflects realistic 30-day binomial variance rather than inflated leakage metrics.

## 5. Risk Assessment, AI Recommendations & Reporting
- **Automated Risk Tiering (`src/risk_assessment.py`)**: Dynamically categorizes every student into `Excellent`, `Good`, `Average`, or `Critical` with filtering and sorting.
- **AI Recommendation Engine (`src/recommendation.py`)**: Generates multi-factor, personalized action plans including exact math for consecutive present days needed to recover 75% compliance, early-warning decline alerts, CGPA tutoring referrals, commute/transport suggestions, and part-time schedule balancing.
- **Reporting (`src/report_generator.py`)**: Produces downloadable **CSV** and publication-grade **PDF** reports (Overall, Individual Student, At-Risk, Monthly, and ML Evaluation) complete with embedded Matplotlib/Seaborn charts.

## 6. Conclusion
The delivered application meets all functional, analytical, UI/UX, and ML integrity requirements for Task `AI-LT-009`, providing an extensible foundation for institutional deployment once connected to live campus attendance feeds.
