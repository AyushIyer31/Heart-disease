"""
utils.py — Shared helpers for the CVD Risk Intelligence Streamlit app.
Loaded by every page via: from utils import *
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ── Paths ─────────────────────────────────────────────────────────────────────
APP_DIR      = Path(__file__).parent
PROJECT_ROOT = APP_DIR.parent
MODELS_DIR   = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# ── Feature schema ────────────────────────────────────────────────────────────
FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]

FEATURE_LABELS = {
    "age":      "Age (years)",
    "sex":      "Sex",
    "cp":       "Chest Pain Type",
    "trestbps": "Resting Blood Pressure (mmHg)",
    "chol":     "Serum Cholesterol (mg/dl)",
    "fbs":      "Fasting Blood Sugar > 120 mg/dl",
    "restecg":  "Resting ECG Result",
    "thalach":  "Max Heart Rate Achieved (bpm)",
    "exang":    "Exercise Induced Angina",
    "oldpeak":  "ST Depression (exercise vs rest)",
    "slope":    "Slope of Peak ST Segment",
    "ca":       "Major Vessels (Fluoroscopy, 0–3)",
    "thal":     "Thalassemia",
}

FEATURE_TOOLTIPS = {
    "age":      "Patient age in years (range: 29–77 in training data)",
    "sex":      "Biological sex: Male (1) or Female (0)",
    "cp":       "1 = Typical angina · 2 = Atypical angina · 3 = Non-anginal pain · 4 = Asymptomatic",
    "trestbps": "Resting blood pressure measured in mmHg at hospital admission",
    "chol":     "Total serum cholesterol in mg/dl",
    "fbs":      "Is fasting blood sugar > 120 mg/dl? 1 = Yes, 0 = No",
    "restecg":  "0 = Normal · 1 = ST-T wave abnormality · 2 = Left ventricular hypertrophy",
    "thalach":  "Maximum heart rate reached during exercise stress test (bpm)",
    "exang":    "Did exercise cause chest pain (angina)? 1 = Yes, 0 = No",
    "oldpeak":  "ST segment depression during exercise compared to rest (in mm)",
    "slope":    "1 = Upsloping · 2 = Flat · 3 = Downsloping  (peak exercise ST segment)",
    "ca":       "Number of major coronary vessels (0–3) visible via fluoroscopy",
    "thal":     "3 = Normal blood flow · 6 = Fixed defect · 7 = Reversible perfusion defect",
}

# Cost metadata (Ontario Health Insurance Program, 1995 CAD)
FEATURE_COSTS = {
    "age": 1.00, "sex": 1.00, "cp": 1.00, "trestbps": 1.00,
    "chol": 7.27, "fbs": 5.20, "restecg": 15.50,
    "thalach": 102.90, "exang": 87.30, "oldpeak": 87.30,
    "slope": 87.30, "ca": 100.90, "thal": 102.90,
}
FEATURE_DELAY = {
    "age": "immediate", "sex": "immediate",
    "cp": "immediate",  "trestbps": "immediate",
    "chol": "delayed",  "fbs": "delayed",  "restecg": "delayed",
    "thalach": "delayed", "exang": "delayed", "oldpeak": "delayed",
    "slope": "delayed", "ca": "delayed", "thal": "delayed",
}
FEATURE_EXPENSE = {
    "age":      (1.00, 1.00),  "sex":      (1.00, 1.00),
    "cp":       (1.00, 1.00),  "trestbps": (1.00, 1.00),
    "chol":     (7.27, 5.17),  "fbs":      (5.20, 3.10),
    "restecg":  (15.50, 15.50),
    "thalach":  (102.90, 1.00), "exang":   (87.30, 1.00),
    "oldpeak":  (87.30, 1.00), "slope":    (87.30, 1.00),
    "ca":       (100.90, 100.90), "thal":  (102.90, 1.00),
}
FEATURE_GROUP = {
    "chol": "A",  "fbs": "A",
    "thalach": "B", "thal": "B",
    "exang": "C",  "oldpeak": "C", "slope": "C",
}

# ── Demo patients ─────────────────────────────────────────────────────────────
DEMO_PATIENT_HIGH = {
    # 67-year-old male, asymptomatic CP, 3 fluoroscopy vessels → disease
    "age": 67.0, "sex": 1.0, "cp": 4.0, "trestbps": 160.0,
    "chol": 286.0, "fbs": 0.0, "restecg": 2.0, "thalach": 108.0,
    "exang": 1.0, "oldpeak": 1.5, "slope": 2.0, "ca": 3.0, "thal": 3.0,
}
DEMO_PATIENT_LOW = {
    # 41-year-old female, atypical CP, no vessels → no disease
    "age": 41.0, "sex": 0.0, "cp": 2.0, "trestbps": 130.0,
    "chol": 204.0, "fbs": 0.0, "restecg": 2.0, "thalach": 172.0,
    "exang": 0.0, "oldpeak": 1.4, "slope": 1.0, "ca": 0.0, "thal": 3.0,
}

COHORT_COLORS = {
    "Cleveland":    "#2196F3",
    "Hungarian":    "#E91E63",
    "Switzerland":  "#4CAF50",
    "VA Long Beach": "#FF9800",
}

# ── Cached loaders ────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading models…")
def load_models():
    """Return (xgb_cal, lr_cal, imputer, xgb_raw) or None if not trained."""
    required = [
        MODELS_DIR / "xgb_model.joblib",
        MODELS_DIR / "lr_model.joblib",
        MODELS_DIR / "imputer.joblib",
        MODELS_DIR / "xgb_raw.joblib",
    ]
    if not all(p.exists() for p in required):
        return None
    return (
        joblib.load(MODELS_DIR / "xgb_model.joblib"),
        joblib.load(MODELS_DIR / "lr_model.joblib"),
        joblib.load(MODELS_DIR / "imputer.joblib"),
        joblib.load(MODELS_DIR / "xgb_raw.joblib"),
    )


@st.cache_resource(show_spinner="Loading artifacts…")
def load_artifacts():
    """Return (metrics, roc_data, shap_importance, cost_curve, metadata) or None."""
    required = [
        ARTIFACTS_DIR / "metrics.json",
        ARTIFACTS_DIR / "roc_data.json",
        ARTIFACTS_DIR / "shap_importance.json",
        ARTIFACTS_DIR / "cost_curve.json",
        ARTIFACTS_DIR / "metadata.json",
    ]
    if not all(p.exists() for p in required):
        return None
    def jload(p):
        with open(p) as f:
            return json.load(f)
    return (
        jload(ARTIFACTS_DIR / "metrics.json"),
        jload(ARTIFACTS_DIR / "roc_data.json"),
        jload(ARTIFACTS_DIR / "shap_importance.json"),
        jload(ARTIFACTS_DIR / "cost_curve.json"),
        jload(ARTIFACTS_DIR / "metadata.json"),
    )


# ── Inference helpers ─────────────────────────────────────────────────────────

def patient_to_df(patient: dict) -> pd.DataFrame:
    return pd.DataFrame([{f: patient.get(f, np.nan) for f in FEATURES}])


def run_prediction(patient: dict, model, imputer) -> tuple[float, pd.DataFrame]:
    """Return (probability, imputed_X_df)."""
    X    = patient_to_df(patient)
    X_imp = pd.DataFrame(imputer.transform(X), columns=FEATURES)
    prob  = float(model.predict_proba(X_imp)[0, 1])
    return prob, X_imp


def risk_tier(prob: float) -> tuple[str, str]:
    """Return (tier_label, hex_color)."""
    if prob < 0.30:
        return "Low",      "#27AE60"
    elif prob < 0.60:
        return "Moderate", "#F39C12"
    else:
        return "High",     "#E74C3C"


# ── Cost helpers ──────────────────────────────────────────────────────────────

def greedy_feature_selection(importances: dict, budget: float,
                              immediate_only: bool = False) -> tuple[list, float]:
    """Select features by importance/cost ratio under budget."""
    candidates = []
    for feat in FEATURES:
        if immediate_only and FEATURE_DELAY[feat] == "delayed":
            continue
        imp   = importances.get(feat, 0.0)
        cost  = FEATURE_COSTS[feat]
        ratio = imp / max(cost, 0.01)
        candidates.append((feat, imp, cost, ratio))
    candidates.sort(key=lambda x: -x[3])

    selected, paid_groups, total_cost = [], set(), 0.0
    for feat, imp, cost, ratio in candidates:
        full, disc = FEATURE_EXPENSE[feat]
        grp = FEATURE_GROUP.get(feat)
        effective = disc if (grp and grp in paid_groups) else full
        if total_cost + effective <= budget:
            selected.append(feat)
            total_cost += effective
            if grp:
                paid_groups.add(grp)
    return selected, round(total_cost, 2)


def compute_effective_cost(features: list[str]) -> float:
    paid_groups, total = set(), 0.0
    for feat in features:
        full, disc = FEATURE_EXPENSE[feat]
        grp = FEATURE_GROUP.get(feat)
        effective = disc if (grp and grp in paid_groups) else full
        total += effective
        if grp:
            paid_groups.add(grp)
    return round(total, 2)


# ── Page config helper ────────────────────────────────────────────────────────

def page_config(title: str) -> None:
    st.set_page_config(
        page_title=f"{title} · CVD Risk Intelligence",
        page_icon="🫀",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def not_trained_warning() -> None:
    st.error(
        "**Models not found.** Please run `python train.py` from the project "
        "root first, then refresh this page.",
        icon="🚨",
    )


GLOBAL_CSS = """
<style>
/* ── typography ── */
[data-testid="stAppViewContainer"] { font-family: 'Inter', sans-serif; }

/* ── metric cards ── */
div[data-testid="metric-container"] {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px 16px;
}

/* ── sidebar ── */
[data-testid="stSidebar"] { background: #0f172a; }
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

/* ── risk badge ── */
.risk-badge {
    display: inline-block;
    padding: 6px 18px;
    border-radius: 999px;
    font-size: 1.1rem;
    font-weight: 700;
    color: white;
    margin-top: 8px;
}

/* ── section headers ── */
.section-header {
    font-size: 1.05rem;
    font-weight: 600;
    color: #1e293b;
    padding: 4px 0 2px;
    border-bottom: 2px solid #e2e8f0;
    margin-bottom: 12px;
}
</style>
"""
