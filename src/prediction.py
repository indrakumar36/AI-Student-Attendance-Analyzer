"""Inference module for predicting future attendance categories and risks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd

from config import CATEGORY_ORDER, MODEL_PATH
from src.model_training import train_and_evaluate_model
from src.preprocessing import ML_FEATURE_COLUMNS, build_inference_features


def load_trained_model(model_path: Path = MODEL_PATH) -> Optional[Dict[str, Any]]:
    """Load saved Joblib model bundle if available."""
    if not Path(model_path).exists():
        return None
    return joblib.load(model_path)


def ensure_model_trained(
    students_df: pd.DataFrame,
    attendance_df: pd.DataFrame,
    model_path: Path = MODEL_PATH,
) -> Optional[Dict[str, Any]]:
    """Load existing model or train one if missing and sufficient data exists."""
    bundle = load_trained_model(model_path)
    if bundle is not None:
        return bundle
    if students_df.empty or attendance_df.empty:
        return None
    if attendance_df["date"].nunique() < 12:
        return None
    return train_and_evaluate_model(students_df, attendance_df, save_path=model_path)


def predict_for_students(
    students_df: pd.DataFrame,
    attendance_df: pd.DataFrame,
    model_bundle: Dict[str, Any],
) -> pd.DataFrame:
    """Run batch ML predictions for all current students."""
    if students_df.empty or model_bundle is None:
        return pd.DataFrame()

    feat_df = build_inference_features(students_df, attendance_df)
    X = feat_df[model_bundle["feature_columns"]].copy()
    pipeline = model_bundle["pipeline"]
    classes = list(model_bundle["classes"])

    preds = pipeline.predict(X)
    probs = pipeline.predict_proba(X)

    out = pd.DataFrame(
        {
            "student_id": feat_df["student_id"],
            "predicted_category": preds,
        }
    )

    for idx, cls_name in enumerate(classes):
        out[f"prob_{cls_name}"] = np.round(probs[:, idx], 4)
    for cat in CATEGORY_ORDER:
        if f"prob_{cat}" not in out.columns:
            out[f"prob_{cat}"] = 0.0

    out["risk_probability"] = np.round(out["prob_Average"] + out["prob_Critical"], 4)
    out["confidence"] = np.round(np.max(probs, axis=1), 4)
    out["ml_risk_label"] = np.where(
        out["risk_probability"] >= 0.50,
        "High Attendance Risk",
        "Low Attendance Risk",
    )
    return out


def predict_single_scenario(
    inputs: Dict[str, Any],
    model_bundle: Dict[str, Any],
) -> Dict[str, Any]:
    """Predict attendance category and risk for a single student or what-if scenario."""
    row = {
        "year": float(inputs.get("year", 1)),
        "cgpa": float(inputs.get("cgpa", 7.0)),
        "distance_from_campus": float(inputs.get("distance_from_campus", 5.0)),
        "hostel_status_bin": 1.0 if str(inputs.get("hostel_status", "No")).lower() == "yes" else 0.0,
        "part_time_job_bin": 1.0 if str(inputs.get("part_time_job", "No")).lower() == "yes" else 0.0,
        "extracurricular_bin": 1.0 if str(inputs.get("extracurricular_activities", "No")).lower() == "yes" else 0.0,
        "hist_attendance_pct": float(inputs.get("hist_attendance_pct", 75.0)),
        "hist_present_days": float(inputs.get("hist_present_days", 45)),
        "hist_absent_days": float(inputs.get("hist_absent_days", 15)),
        "hist_recent_14d_pct": float(inputs.get("hist_recent_14d_pct", 75.0)),
        "hist_trend": float(inputs.get("hist_trend", 0.0)),
        "hist_max_absence_streak": float(inputs.get("hist_max_absence_streak", 2)),
    }
    X = pd.DataFrame([row])[model_bundle["feature_columns"]]
    pipeline = model_bundle["pipeline"]
    classes = list(model_bundle["classes"])

    pred_cat = str(pipeline.predict(X)[0])
    probs = pipeline.predict_proba(X)[0]

    prob_map = {cat: 0.0 for cat in CATEGORY_ORDER}
    for cls_name, p in zip(classes, probs):
        prob_map[str(cls_name)] = round(float(p), 4)

    risk_prob = round(prob_map["Average"] + prob_map["Critical"], 4)
    risk_label = "High Attendance Risk" if risk_prob >= 0.50 else "Low Attendance Risk"

    return {
        "predicted_category": pred_cat,
        "risk_label": risk_label,
        "risk_probability": risk_prob,
        "confidence": round(float(np.max(probs)), 4),
        "class_probabilities": prob_map,
    }
