"""Machine Learning model training and evaluation (Random Forest, leakage-free)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import (
    CATEGORY_ORDER,
    MODEL_PATH,
    OBSERVATION_RATIO,
    RANDOM_SEED,
    TEST_SIZE,
    ensure_directories,
)
from src.preprocessing import (
    FEATURE_DISPLAY_NAMES,
    ML_FEATURE_COLUMNS,
    prepare_temporal_ml_dataset,
)

MODEL_LIMITATIONS = [
    "Trained on available historical snapshots; sudden external events (illness, family emergencies, schedule changes) cannot be foreseen from prior attendance alone.",
    "Synthetic sample data models realistic probabilistic tendencies rather than real institutional records; retrain on real campus data before production deployment.",
    "Borderline students near the 75% or 60% thresholds exhibit higher classification uncertainty across adjacent categories.",
    "Assumes consistent working-day definitions and accurate daily attendance logging without unrecorded excused absences.",
]


def train_and_evaluate_model(
    students_df: pd.DataFrame,
    attendance_df: pd.DataFrame,
    save_path: Path = MODEL_PATH,
    observation_ratio: float = OBSERVATION_RATIO,
) -> Dict[str, Any]:
    """Train Random Forest Classifier on strictly chronological split and persist with Joblib."""
    ensure_directories()

    dataset, split_meta = prepare_temporal_ml_dataset(
        students_df, attendance_df, observation_ratio=observation_ratio
    )

    X = dataset[ML_FEATURE_COLUMNS].copy()
    y = dataset["target_category"].copy()

    # Use stratified split when every present class has at least 2 samples
    class_counts = y.value_counts()
    can_stratify = (len(class_counts) > 1) and (class_counts.min() >= 2)
    stratify_target = y if can_stratify else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=stratify_target,
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=6,
                    min_samples_leaf=4,
                    min_samples_split=6,
                    random_state=RANDOM_SEED,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)

    present_labels = [c for c in CATEGORY_ORDER if c in set(y.unique()) or c in set(y_pred)]
    cm = confusion_matrix(y_test, y_pred, labels=present_labels)

    clf_report_dict = classification_report(
        y_test,
        y_pred,
        labels=present_labels,
        output_dict=True,
        zero_division=0,
    )
    report_rows = []
    for label in present_labels:
        metrics_row = clf_report_dict.get(label, {})
        report_rows.append(
            {
                "Category": label,
                "Precision": round(float(metrics_row.get("precision", 0.0)), 4),
                "Recall": round(float(metrics_row.get("recall", 0.0)), 4),
                "F1-Score": round(float(metrics_row.get("f1-score", 0.0)), 4),
                "Support": int(metrics_row.get("support", 0)),
            }
        )
    report_df = pd.DataFrame(report_rows)

    # Binary Risk Evaluation derived from predicted category (<75% = Average or Critical)
    at_risk_classes = {"Average", "Critical"}
    y_test_risk = np.array([1 if lbl in at_risk_classes else 0 for lbl in y_test])
    y_pred_risk = np.array([1 if lbl in at_risk_classes else 0 for lbl in y_pred])

    rf_model: RandomForestClassifier = pipeline.named_steps["classifier"]
    importances = rf_model.feature_importances_
    fi_df = (
        pd.DataFrame(
            {
                "feature": ML_FEATURE_COLUMNS,
                "feature_name": [FEATURE_DISPLAY_NAMES.get(f, f) for f in ML_FEATURE_COLUMNS],
                "importance": np.round(importances, 4),
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    metrics = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_weighted": round(
            float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "recall_weighted": round(
            float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "f1_weighted": round(
            float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
        ),
        "precision_macro": round(
            float(precision_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_test, y_pred, average="macro", zero_division=0)), 4
        ),
        "binary_risk_accuracy": round(float(accuracy_score(y_test_risk, y_pred_risk)), 4),
        "binary_risk_precision": round(
            float(precision_score(y_test_risk, y_pred_risk, zero_division=0)), 4
        ),
        "binary_risk_recall": round(
            float(recall_score(y_test_risk, y_pred_risk, zero_division=0)), 4
        ),
        "binary_risk_f1": round(
            float(f1_score(y_test_risk, y_pred_risk, zero_division=0)), 4
        ),
        "labels": present_labels,
        "confusion_matrix": cm.tolist(),
        "classification_report_df": report_df,
        "feature_importance_df": fi_df,
        "mean_confidence": round(float(np.max(y_proba, axis=1).mean()), 4),
    }

    bundle = {
        "pipeline": pipeline,
        "feature_columns": ML_FEATURE_COLUMNS,
        "classes": list(rf_model.classes_),
        "metrics": metrics,
        "split_meta": split_meta,
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_type": "RandomForestClassifier (Scikit-learn)",
        "limitations": MODEL_LIMITATIONS,
    }

    joblib.dump(bundle, save_path)
    return bundle
