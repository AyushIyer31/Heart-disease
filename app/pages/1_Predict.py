"""
1_Predict.py — Risk Prediction Page
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import streamlit as st
from utils import (
    DEMO_PATIENT_HIGH, DEMO_PATIENT_LOW, FEATURE_LABELS, FEATURE_TOOLTIPS,
    GLOBAL_CSS, load_models, not_trained_warning, page_config, risk_tier, run_prediction,
)

page_config("Predict")
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
st.title("🔮 Risk Prediction")
st.caption(
    "Enter the 13 standard UCI Heart Disease clinical features to get a "
    "calibrated probability of cardiovascular disease."
)

# ── Guard: models must exist ──────────────────────────────────────────────────
result = load_models()
if result is None:
    not_trained_warning()
    st.stop()
xgb_cal, lr_cal, imputer, xgb_raw = result

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Controls")
    model_choice = st.radio(
        "Model",
        ["XGBoost (calibrated)", "Logistic Regression (calibrated)"],
        index=0,
    )
    threshold = st.slider(
        "Decision threshold",
        min_value=0.10, max_value=0.90, value=0.50, step=0.01,
        help="Probability above this value is classified as disease positive.",
    )
    st.markdown("---")
    st.markdown("**Threshold trade-off**")
    st.caption(
        "Lower threshold → higher sensitivity (catch more cases, more false positives).  \n"
        "Higher threshold → higher specificity (fewer false alarms, may miss cases)."
    )
    st.markdown("---")

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        if st.button("👤 High-Risk Demo", use_container_width=True):
            st.session_state["patient"] = DEMO_PATIENT_HIGH.copy()
            st.session_state["demo_loaded"] = True
    with col_d2:
        if st.button("💚 Low-Risk Demo", use_container_width=True):
            st.session_state["patient"] = DEMO_PATIENT_LOW.copy()
            st.session_state["demo_loaded"] = True

# ── Pre-fill from session state if demo was loaded ────────────────────────────
saved = st.session_state.get("patient", {})

def _v(key, default):
    return saved.get(key, default)

# ── Patient input form ────────────────────────────────────────────────────────
with st.form("patient_form"):
    st.markdown('<div class="section-header">Patient Clinical Data</div>',
                unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("**Demographics & Vitals**")
        age = st.number_input(
            f"{FEATURE_LABELS['age']}",
            min_value=20, max_value=90, value=int(_v("age", 55)),
            help=FEATURE_TOOLTIPS["age"],
        )
        sex = st.selectbox(
            f"{FEATURE_LABELS['sex']}",
            options=[(1.0, "Male"), (0.0, "Female")],
            index=0 if _v("sex", 1.0) == 1.0 else 1,
            format_func=lambda x: x[1],
            help=FEATURE_TOOLTIPS["sex"],
        )
        trestbps = st.slider(
            f"{FEATURE_LABELS['trestbps']}",
            80, 220, int(_v("trestbps", 130)),
            help=FEATURE_TOOLTIPS["trestbps"],
        )
        chol = st.slider(
            f"{FEATURE_LABELS['chol']}",
            100, 600, int(_v("chol", 240)),
            help=FEATURE_TOOLTIPS["chol"],
        )

    with c2:
        st.markdown("**Symptoms & Tests**")
        cp_map = {1.0: "1 — Typical Angina", 2.0: "2 — Atypical Angina",
                  3.0: "3 — Non-Anginal Pain", 4.0: "4 — Asymptomatic"}
        cp = st.selectbox(
            f"{FEATURE_LABELS['cp']}",
            options=list(cp_map.keys()),
            index=list(cp_map.keys()).index(_v("cp", 3.0)),
            format_func=lambda x: cp_map[x],
            help=FEATURE_TOOLTIPS["cp"],
        )
        fbs = st.selectbox(
            f"{FEATURE_LABELS['fbs']}",
            options=[(0.0, "No (≤120 mg/dl)"), (1.0, "Yes (>120 mg/dl)")],
            index=0 if _v("fbs", 0.0) == 0.0 else 1,
            format_func=lambda x: x[1],
            help=FEATURE_TOOLTIPS["fbs"],
        )
        ecg_map = {0.0: "0 — Normal", 1.0: "1 — ST-T Abnormality",
                   2.0: "2 — LV Hypertrophy"}
        restecg = st.selectbox(
            f"{FEATURE_LABELS['restecg']}",
            options=list(ecg_map.keys()),
            index=list(ecg_map.keys()).index(_v("restecg", 0.0)),
            format_func=lambda x: ecg_map[x],
            help=FEATURE_TOOLTIPS["restecg"],
        )
        thalach = st.slider(
            f"{FEATURE_LABELS['thalach']}",
            60, 220, int(_v("thalach", 150)),
            help=FEATURE_TOOLTIPS["thalach"],
        )

    with c3:
        st.markdown("**Exercise & Advanced Tests**")
        exang = st.selectbox(
            f"{FEATURE_LABELS['exang']}",
            options=[(0.0, "No"), (1.0, "Yes")],
            index=0 if _v("exang", 0.0) == 0.0 else 1,
            format_func=lambda x: x[1],
            help=FEATURE_TOOLTIPS["exang"],
        )
        oldpeak = st.slider(
            f"{FEATURE_LABELS['oldpeak']}",
            0.0, 7.0, float(_v("oldpeak", 1.0)), step=0.1,
            help=FEATURE_TOOLTIPS["oldpeak"],
        )
        slope_map = {1.0: "1 — Upsloping", 2.0: "2 — Flat", 3.0: "3 — Downsloping"}
        slope = st.selectbox(
            f"{FEATURE_LABELS['slope']}",
            options=list(slope_map.keys()),
            index=list(slope_map.keys()).index(_v("slope", 1.0)),
            format_func=lambda x: slope_map[x],
            help=FEATURE_TOOLTIPS["slope"],
        )
        ca = st.selectbox(
            f"{FEATURE_LABELS['ca']}",
            options=[0.0, 1.0, 2.0, 3.0],
            index=int(_v("ca", 0.0)),
            format_func=lambda x: f"{int(x)} vessel{'s' if x != 1 else ''}",
            help=FEATURE_TOOLTIPS["ca"],
        )
        thal_map = {3.0: "3 — Normal", 6.0: "6 — Fixed Defect",
                    7.0: "7 — Reversible Defect"}
        thal = st.selectbox(
            f"{FEATURE_LABELS['thal']}",
            options=list(thal_map.keys()),
            index=list(thal_map.keys()).index(_v("thal", 3.0)),
            format_func=lambda x: thal_map[x],
            help=FEATURE_TOOLTIPS["thal"],
        )

    submitted = st.form_submit_button("🔍 Run Prediction", use_container_width=True,
                                       type="primary")

# ── Run prediction ────────────────────────────────────────────────────────────
if submitted or st.session_state.get("demo_loaded"):
    # Unwrap tuple selectboxes
    sex_val    = sex[0]    if isinstance(sex,    tuple) else sex
    fbs_val    = fbs[0]    if isinstance(fbs,    tuple) else fbs
    exang_val  = exang[0]  if isinstance(exang,  tuple) else exang

    patient = {
        "age":      float(age),
        "sex":      float(sex_val),
        "cp":       float(cp),
        "trestbps": float(trestbps),
        "chol":     float(chol),
        "fbs":      float(fbs_val),
        "restecg":  float(restecg),
        "thalach":  float(thalach),
        "exang":    float(exang_val),
        "oldpeak":  float(oldpeak),
        "slope":    float(slope),
        "ca":       float(ca),
        "thal":     float(thal),
    }

    # Store in session state for Explain page
    st.session_state["patient"]      = patient
    st.session_state["threshold"]    = threshold
    st.session_state["model_choice"] = model_choice
    st.session_state["demo_loaded"]  = False

    model = xgb_cal if "XGBoost" in model_choice else lr_cal
    prob, X_imp = run_prediction(patient, model, imputer)
    st.session_state["prob"]  = prob
    st.session_state["X_imp"] = X_imp

    tier, color = risk_tier(prob)
    classification = "POSITIVE" if prob >= threshold else "NEGATIVE"
    cls_color      = "#E74C3C" if classification == "POSITIVE" else "#27AE60"

    # ── Results ───────────────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown("### Prediction Results")

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("CVD Probability", f"{prob*100:.1f}%")
    r2.metric("Risk Tier",       tier)
    r3.metric("Classification",  classification,
              delta=f"Threshold: {threshold:.2f}",
              delta_color="off")
    r4.metric("Model",           model_choice.split()[0])

    # Probability gauge
    st.markdown(f"""
<div style="margin-top:12px;">
  <div style="display:flex; align-items:center; gap:12px;">
    <div style="flex:1; background:#e2e8f0; border-radius:999px; height:22px; overflow:hidden;">
      <div style="width:{prob*100:.1f}%; background:{color}; height:100%;
                  border-radius:999px; transition:width 0.4s;"></div>
    </div>
    <span style="font-weight:700; font-size:1.1rem; color:{color};">
      {prob*100:.1f}%
    </span>
    <span class="risk-badge" style="background:{cls_color};">{classification}</span>
    <span class="risk-badge" style="background:{color};">{tier} Risk</span>
  </div>
  <div style="display:flex; justify-content:space-between; font-size:0.78rem;
              color:#94a3b8; margin-top:4px;">
    <span>0%</span>
    <span style="margin-left:{threshold*100:.0f}%">▲ threshold</span>
    <span>100%</span>
  </div>
</div>
""", unsafe_allow_html=True)

    # Sensitivity / Specificity at chosen threshold (from artifacts)
    from utils import load_artifacts
    arts = load_artifacts()
    if arts:
        metrics, *_ = arts
        clev = metrics.get("Cleveland", {}).get("xgboost", {})
        st.markdown("---")
        st.caption(
            f"At threshold = {threshold:.2f}:  "
            f"**Sensitivity ≈ {clev.get('sensitivity',0):.2f}** "
            f"(rate at which true disease is detected)   |   "
            f"**Specificity ≈ {clev.get('specificity',0):.2f}** "
            f"(rate at which healthy patients are correctly ruled out).  "
            f"These are fixed Cleveland test-set values — "
            f"actual values shift with your threshold choice."
        )

    # Patient summary card
    with st.expander("📋 Patient data summary"):
        import pandas as pd
        rows = [{"Feature": FEATURE_LABELS[f], "Value": patient[f]} for f in patient]
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.info(
        "Head to the **🧠 Explain** page to see which features drove this prediction.",
        icon="ℹ️",
    )
