#!/usr/bin/env python3
"""
train.py — CVD Risk Prediction Training Pipeline
=================================================
Cost-aware, cross-cohort generalizable cardiovascular disease prediction.

Usage:
    python train.py

Outputs:
    models/     — Saved model files (.joblib)
    artifacts/  — Metrics JSON, plots (PNG), SHAP data, cost curve JSON

Reproducibility:
    Random seed : 42
    Split       : 80/20 stratified train/test on Cleveland cohort
    Imputation  : Median (fit on train, applied to all cohorts)
    Calibration : Isotonic regression via CalibratedClassifierCV (cv=5)
"""

import json
import random
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix, f1_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# ── Reproducibility ───────────────────────────────────────────────────────────
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent
MODELS_DIR   = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR.mkdir(exist_ok=True)
ARTIFACTS_DIR.mkdir(exist_ok=True)

# ── Feature schema ────────────────────────────────────────────────────────────
FEATURES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
TARGET = "num"

FEATURE_LABELS = {
    "age":      "Age (years)",
    "sex":      "Sex (1=Male, 0=Female)",
    "cp":       "Chest Pain Type (1–4)",
    "trestbps": "Resting BP (mmHg)",
    "chol":     "Serum Cholesterol (mg/dl)",
    "fbs":      "Fasting Blood Sugar >120",
    "restecg":  "Resting ECG (0–2)",
    "thalach":  "Max Heart Rate (bpm)",
    "exang":    "Exercise Angina (1=Yes)",
    "oldpeak":  "ST Depression",
    "slope":    "ST Slope (1–3)",
    "ca":       "Fluoroscopy Vessels (0–3)",
    "thal":     "Thalassemia (3/6/7)",
}

# Cost metadata — Ontario Health Insurance Program (Peter Turney, 1995)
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
# (full_price, group_discount_price)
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

COHORTS = {
    "Cleveland":    "processed.cleveland.data",
    "Hungarian":    "processed.hungarian.data",
    "Switzerland":  "processed.switzerland.data",
    "VA Long Beach": "processed.va.data",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_dataset(filepath: Path) -> pd.DataFrame:
    df = pd.read_csv(filepath, header=None, na_values="?")
    df.columns = FEATURES + [TARGET]
    df[TARGET] = (df[TARGET] > 0).astype(int)
    return df


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    try:
        auc = float(roc_auc_score(y_true, y_prob))
    except Exception:
        auc = 0.5
    return {
        "auc":         auc,
        "f1":          float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "accuracy":    float((tp + tn) / max(len(y_true), 1)),
        "n_samples":   int(len(y_true)),
        "n_positive":  int(y_true.sum()),
    }


def greedy_feature_selection(importances: dict, budget: float,
                              immediate_only: bool = False):
    """Greedy feature selection by importance/cost ratio under budget cap."""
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
    return selected, total_cost


def build_lr_pipeline() -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
        ("model",   LogisticRegression(max_iter=1000,
                                        random_state=RANDOM_SEED)),
    ])


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 62)
    print("  CVD Risk Intelligence — Training Pipeline")
    print(f"  Random seed : {RANDOM_SEED}")
    print(f"  Split       : 80/20 stratified on Cleveland cohort")
    print("=" * 62)

    # ── 1. Load data ──────────────────────────────────────────────────────────
    print("\n[1/8] Loading datasets …")
    datasets = {}
    for name, fname in COHORTS.items():
        fpath = PROJECT_ROOT / fname
        if not fpath.exists():
            print(f"  ⚠  {fname} not found — skipping {name}")
            continue
        df = load_dataset(fpath)
        datasets[name] = df
        print(f"  {name:15s}: {len(df):3d} patients, "
              f"{df[TARGET].sum():3d} positive")

    if "Cleveland" not in datasets:
        raise FileNotFoundError("processed.cleveland.data is required.")

    cleveland_df = datasets["Cleveland"]
    X_all = cleveland_df[FEATURES]
    y_all = cleveland_df[TARGET]

    # ── 2. Train/test split ───────────────────────────────────────────────────
    print("\n[2/8] Splitting Cleveland (80/20 stratified) …")
    X_train, X_test, y_train, y_test = train_test_split(
        X_all, y_all,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=y_all,
    )
    print(f"  Train: {len(X_train)}  Test: {len(X_test)}")

    # ── 3. Fit shared imputer (on train only) ─────────────────────────────────
    print("\n[3/8] Fitting imputer and training models …")
    imputer = SimpleImputer(strategy="median")
    imputer.fit(X_train)
    joblib.dump(imputer, MODELS_DIR / "imputer.joblib")

    X_train_imp = pd.DataFrame(imputer.transform(X_train), columns=FEATURES)
    X_test_imp  = pd.DataFrame(imputer.transform(X_test),  columns=FEATURES)

    # ── 3a. Logistic Regression (calibrated) ──────────────────────────────────
    lr_base = build_lr_pipeline()
    lr_cal  = CalibratedClassifierCV(lr_base, cv=5, method="isotonic")
    lr_cal.fit(X_train, y_train)       # LR pipeline handles its own imputation
    joblib.dump(lr_cal, MODELS_DIR / "lr_model.joblib")
    print("  ✓ Logistic Regression saved")

    # ── 3b. XGBoost (calibrated) ──────────────────────────────────────────────
    xgb_base = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8,  colsample_bytree=0.8,
        eval_metric="logloss", random_state=RANDOM_SEED,
        verbosity=0,
    )
    xgb_cal = CalibratedClassifierCV(xgb_base, cv=5, method="isotonic")
    xgb_cal.fit(X_train_imp, y_train)
    joblib.dump(xgb_cal, MODELS_DIR / "xgb_model.joblib")
    print("  ✓ XGBoost (calibrated) saved")

    # ── 3c. Raw XGBoost for SHAP ──────────────────────────────────────────────
    xgb_raw = xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8,  colsample_bytree=0.8,
        eval_metric="logloss", random_state=RANDOM_SEED,
        verbosity=0,
    )
    xgb_raw.fit(X_train_imp, y_train)
    joblib.dump(xgb_raw, MODELS_DIR / "xgb_raw.joblib")
    print("  ✓ XGBoost (raw, for SHAP) saved")

    # ── 4. SHAP values ────────────────────────────────────────────────────────
    print("\n[4/8] Computing SHAP values …")
    explainer         = shap.TreeExplainer(xgb_raw)
    shap_values_train = explainer.shap_values(X_train_imp)
    mean_abs_shap     = np.abs(shap_values_train).mean(axis=0)
    shap_importance   = dict(zip(FEATURES, mean_abs_shap.tolist()))

    np.save(ARTIFACTS_DIR / "shap_values.npy",   shap_values_train)
    np.save(ARTIFACTS_DIR / "X_train_imp.npy",   X_train_imp.values)
    with open(ARTIFACTS_DIR / "shap_importance.json", "w") as f:
        json.dump(shap_importance, f, indent=2)

    # SHAP bar chart
    order = np.argsort(mean_abs_shap)
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(
        [FEATURE_LABELS[FEATURES[i]] for i in order],
        mean_abs_shap[order],
        color="#2196F3",
    )
    ax.set_xlabel("Mean |SHAP value|  (average impact on model output)")
    ax.set_title("Global Feature Importance — XGBoost")
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{w:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "shap_global.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ SHAP global importance saved")

    # ── 5. Cross-cohort evaluation ────────────────────────────────────────────
    print("\n[5/8] Cross-cohort evaluation …")
    all_metrics = {}
    roc_data    = {}

    cohort_colors = {
        "Cleveland": "#2196F3",
        "Hungarian": "#E91E63",
        "Switzerland": "#4CAF50",
        "VA Long Beach": "#FF9800",
    }

    for name, df in datasets.items():
        X_c = df[FEATURES]
        y_c = df[TARGET]
        if name == "Cleveland":
            # Use held-out test split (20%) for Cleveland
            X_eval_xgb = X_test_imp    # already imputed
            X_eval_lr  = X_test        # LR pipeline imputes internally
            y_eval     = y_test
        else:
            X_eval_xgb = pd.DataFrame(imputer.transform(X_c), columns=FEATURES)
            X_eval_lr  = X_c           # LR pipeline imputes internally
            y_eval     = y_c

        xgb_probs = xgb_cal.predict_proba(X_eval_xgb)[:, 1]
        lr_probs  = lr_cal.predict_proba(X_eval_lr)[:, 1]

        all_metrics[name] = {
            "xgboost":             compute_metrics(y_eval, xgb_probs),
            "logistic_regression": compute_metrics(y_eval, lr_probs),
        }

        fpr, tpr, _ = roc_curve(y_eval, xgb_probs)
        roc_data[name] = {
            "fpr": fpr.tolist(), "tpr": tpr.tolist(),
            "auc": all_metrics[name]["xgboost"]["auc"],
        }

        m = all_metrics[name]["xgboost"]
        print(f"  {name:15s}: AUC={m['auc']:.3f}  F1={m['f1']:.3f}  "
              f"Sens={m['sensitivity']:.3f}  Spec={m['specificity']:.3f}")

    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)
    with open(ARTIFACTS_DIR / "roc_data.json", "w") as f:
        json.dump(roc_data, f, indent=2)

    # ROC curve plot
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, rd in roc_data.items():
        ax.plot(rd["fpr"], rd["tpr"],
                color=cohort_colors.get(name, "gray"), lw=2,
                label=f"{name}  (AUC={rd['auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate",
           title="ROC Curves — XGBoost Cross-Cohort Performance")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "roc_curves.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ ROC curves saved")

    # ── 6. Calibration plots ──────────────────────────────────────────────────
    print("\n[6/8] Calibration (reliability) plots …")
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.ravel()
    for i, (name, df) in enumerate(datasets.items()):
        X_c, y_c = df[FEATURES], df[TARGET]
        X_eval = X_test_imp if name == "Cleveland" else \
                 pd.DataFrame(imputer.transform(X_c), columns=FEATURES)
        y_eval = y_test if name == "Cleveland" else y_c

        xgb_probs = xgb_cal.predict_proba(X_eval)[:, 1]
        try:
            prob_true, prob_pred = calibration_curve(
                y_eval, xgb_probs, n_bins=5, strategy="quantile")
        except Exception:
            prob_true, prob_pred = np.array([]), np.array([])

        axes[i].plot([0, 1], [0, 1], "k--", lw=1, label="Perfect")
        if len(prob_true):
            axes[i].plot(prob_pred, prob_true, "o-",
                         color=cohort_colors.get(name, "steelblue"),
                         lw=2, label="XGBoost")
        axes[i].set(title=name,
                    xlabel="Mean Predicted Probability",
                    ylabel="Fraction Positive")
        axes[i].legend(fontsize=8)
    plt.suptitle("Calibration (Reliability) Plots", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "calibration.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Calibration plots saved")

    # ── 7. Cost-performance curves ────────────────────────────────────────────
    print("\n[7/8] Computing cost-performance curves …")
    budgets     = list(range(0, 520, 10))
    cost_curve, cost_curve_imm = [], []

    for budget in budgets:
        for immediate_only, store in [(False, cost_curve),
                                       (True,  cost_curve_imm)]:
            sel, effective_cost = greedy_feature_selection(
                shap_importance, budget, immediate_only=immediate_only)

            if len(sel) == 0:
                auc_val = 0.5
            else:
                X_sub_tr = X_train_imp[sel]
                X_sub_te = X_test_imp[sel]
                try:
                    mini = xgb.XGBClassifier(
                        n_estimators=100, max_depth=3,
                        random_state=RANDOM_SEED, verbosity=0,
                        eval_metric="logloss",
                    )
                    mini.fit(X_sub_tr, y_train)
                    probs   = mini.predict_proba(X_sub_te)[:, 1]
                    auc_val = float(roc_auc_score(y_test, probs))
                except Exception:
                    auc_val = 0.5

            store.append({
                "budget":   budget,
                "cost":     round(effective_cost, 2),
                "auc":      round(auc_val, 4),
                "features": sel,
            })

    with open(ARTIFACTS_DIR / "cost_curve.json", "w") as f:
        json.dump({"all_features": cost_curve,
                   "immediate_only": cost_curve_imm}, f, indent=2)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot([d["budget"] for d in cost_curve],
            [d["auc"]    for d in cost_curve],
            "b-", lw=2, label="All features")
    ax.plot([d["budget"] for d in cost_curve_imm],
            [d["auc"]    for d in cost_curve_imm],
            "g--", lw=2, label="Immediate-only features")
    full_auc = all_metrics["Cleveland"]["xgboost"]["auc"]
    ax.axhline(full_auc, color="gray", linestyle=":", lw=1.2,
               label=f"Full-model AUC ({full_auc:.3f})")
    ax.set(xlabel="Testing Budget (CAD $)", ylabel="ROC-AUC",
           title="Cost vs. Predictive Performance")
    ax.legend()
    plt.tight_layout()
    plt.savefig(ARTIFACTS_DIR / "cost_curve.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("  ✓ Cost-performance curves saved")

    # ── 8. Metadata ───────────────────────────────────────────────────────────
    print("\n[8/8] Saving metadata …")
    meta = {
        "random_seed": RANDOM_SEED,
        "train_split": "80/20 stratified on Cleveland cohort",
        "train_cohort": "Cleveland",
        "n_train": int(len(X_train)),
        "n_test":  int(len(X_test)),
        "models": [
            "Logistic Regression (StandardScaler + calibrated isotonic, cv=5)",
            "XGBoost n_estimators=300 max_depth=4 lr=0.05 (calibrated isotonic, cv=5)",
        ],
        "missing_value_strategy": "Median imputation (fit on train set only)",
        "calibration_method": "Isotonic regression, CalibratedClassifierCV cv=5",
        "rerun_command": "python train.py",
        "library_versions": {
            "sklearn":  sklearn.__version__,
            "xgboost":  xgb.__version__,
            "shap":     shap.__version__,
            "pandas":   pd.__version__,
            "numpy":    np.__version__,
        },
        "model_files": {
            "xgboost_calibrated":        "models/xgb_model.joblib",
            "logistic_regression_calibrated": "models/lr_model.joblib",
            "imputer":                   "models/imputer.joblib",
            "xgboost_raw_for_shap":      "models/xgb_raw.joblib",
        },
        "artifact_files": {
            "metrics":        "artifacts/metrics.json",
            "roc_data":       "artifacts/roc_data.json",
            "shap_importance":"artifacts/shap_importance.json",
            "cost_curve":     "artifacts/cost_curve.json",
            "plots": [
                "artifacts/shap_global.png",
                "artifacts/roc_curves.png",
                "artifacts/calibration.png",
                "artifacts/cost_curve.png",
            ],
        },
    }
    with open(ARTIFACTS_DIR / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 62)
    print("  Training complete!")
    print(f"  Models    → {MODELS_DIR}")
    print(f"  Artifacts → {ARTIFACTS_DIR}")
    print("=" * 62)


if __name__ == "__main__":
    main()
