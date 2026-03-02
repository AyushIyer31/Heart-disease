"""
2_Explain.py — Interpretability / SHAP Explanations Page
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
from utils import (
    ARTIFACTS_DIR, DEMO_PATIENT_HIGH, FEATURE_LABELS, FEATURE_TOOLTIPS,
    GLOBAL_CSS, FEATURES, load_models, not_trained_warning, page_config,
    risk_tier, run_prediction,
)

page_config("Explain")
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
st.title("🧠 Explainability")
st.caption(
    "Global feature importance (SHAP mean |value| across training set) and a "
    "personalised local explanation for the current patient."
)

# ── Guard ─────────────────────────────────────────────────────────────────────
result = load_models()
if result is None:
    not_trained_warning()
    st.stop()
xgb_cal, lr_cal, imputer, xgb_raw = result

# ── Load precomputed SHAP data ────────────────────────────────────────────────
shap_importance_path = ARTIFACTS_DIR / "shap_importance.json"
shap_values_path     = ARTIFACTS_DIR / "shap_values.npy"
x_train_path         = ARTIFACTS_DIR / "X_train_imp.npy"

if not shap_importance_path.exists():
    not_trained_warning()
    st.stop()

import json
with open(shap_importance_path) as f:
    shap_importance = json.load(f)

shap_values_train = np.load(shap_values_path)
X_train_imp       = pd.DataFrame(np.load(x_train_path), columns=FEATURES)

# ── Get current patient (from session state or demo) ─────────────────────────
patient = st.session_state.get("patient", DEMO_PATIENT_HIGH)
if "patient" not in st.session_state:
    st.info("No patient entered yet — showing **High-Risk Demo Patient**. "
            "Go to Predict to enter your own data.", icon="ℹ️")

prob_val = st.session_state.get("prob", None)

# ── Compute local SHAP for this patient ──────────────────────────────────────
X_pat = pd.DataFrame([{f: patient.get(f, np.nan) for f in FEATURES}])
X_pat_imp = pd.DataFrame(imputer.transform(X_pat), columns=FEATURES)

explainer   = shap.TreeExplainer(xgb_raw)
shap_local  = explainer.shap_values(X_pat_imp)[0]    # shape (13,)
base_value  = float(explainer.expected_value)

if prob_val is None:
    prob_val, _ = run_prediction(patient, xgb_cal, imputer)

tier, tier_color = risk_tier(prob_val)

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_global, tab_local, tab_plain = st.tabs([
    "🌍 Global Importance",
    "🔬 Local (Patient) Explanation",
    "💬 Plain-Language Summary",
])

# ── Tab 1: Global importance ─────────────────────────────────────────────────
with tab_global:
    st.markdown("**Mean absolute SHAP value across the Cleveland training set.**  "
                "Higher = more influential on average.")

    order = sorted(FEATURES, key=lambda f: shap_importance[f])
    vals  = [shap_importance[f] for f in order]
    labels = [FEATURE_LABELS[f] for f in order]

    fig = go.Figure(go.Bar(
        x=vals, y=labels, orientation="h",
        marker=dict(
            color=vals,
            colorscale=[[0, "#bfdbfe"], [1, "#1d4ed8"]],
            showscale=False,
        ),
        text=[f"{v:.3f}" for v in vals],
        textposition="outside",
    ))
    fig.update_layout(
        height=460, margin=dict(l=0, r=60, t=10, b=40),
        xaxis_title="Mean |SHAP value|",
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(size=12),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("What is a SHAP value?"):
        st.markdown("""
**SHAP (SHapley Additive exPlanations)** attributes each feature's contribution
to the model's output using concepts from cooperative game theory.

- **Positive SHAP** → that feature pushes the prediction *toward* disease.
- **Negative SHAP** → that feature pushes the prediction *toward* no disease.
- The *mean absolute* value shown here summarises average influence across all
  training patients — regardless of direction.

SHAP values are the gold standard for ML interpretability because they satisfy
**completeness** (values sum to the prediction) and **consistency** (better
features always get higher attribution).
""")

# ── Tab 2: Local SHAP waterfall ───────────────────────────────────────────────
with tab_local:
    st.markdown(
        f"**Patient probability: {prob_val*100:.1f}%** "
        f"<span class='risk-badge' style='background:{tier_color};'>{tier} Risk</span>",
        unsafe_allow_html=True,
    )
    st.markdown(f"Model baseline (training average): **{base_value:.3f}**")

    # Build waterfall data
    order_idx = np.argsort(np.abs(shap_local))[::-1]  # most important first
    top_n = 13  # show all

    feat_ordered  = [FEATURES[i]       for i in order_idx[:top_n]]
    shap_ordered  = [shap_local[i]     for i in order_idx[:top_n]]
    val_ordered   = [X_pat_imp.iloc[0, i] for i in order_idx[:top_n]]
    label_ordered = [FEATURE_LABELS[f] for f in feat_ordered]

    colors = ["#ef4444" if s > 0 else "#22c55e" for s in shap_ordered]

    # Cumulative for positioning
    cumulative = [base_value]
    for s in shap_ordered:
        cumulative.append(cumulative[-1] + s)

    fig2 = go.Figure()
    for i, (lbl, sv, fv, clr) in enumerate(
            zip(label_ordered, shap_ordered, val_ordered, colors)):
        start = cumulative[i]
        fig2.add_trace(go.Bar(
            x=[abs(sv)],
            y=[f"{lbl} = {fv:.2g}"],
            orientation="h",
            base=[min(start, start + sv)],
            marker_color=clr,
            showlegend=False,
            hovertemplate=(
                f"<b>{lbl}</b><br>Value: {fv:.2g}<br>"
                f"SHAP: {sv:+.4f}<extra></extra>"
            ),
        ))

    fig2.add_vline(x=base_value, line_dash="dot", line_color="gray",
                   annotation_text=f"Baseline {base_value:.3f}")
    fig2.add_vline(x=prob_val,   line_dash="solid", line_color=tier_color,
                   line_width=2,
                   annotation_text=f"Prediction {prob_val:.3f}",
                   annotation_font_color=tier_color)

    fig2.update_layout(
        height=480, barmode="overlay",
        margin=dict(l=0, r=60, t=20, b=40),
        xaxis_title="Model output (probability)",
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(size=11),
    )
    fig2.update_xaxes(showgrid=True, gridcolor="#f1f5f9",
                       range=[0, 1.05])
    st.plotly_chart(fig2, use_container_width=True)

    st.caption(
        "🔴 Red bars push the prediction **toward disease**.  "
        "🟢 Green bars push it **toward no disease**.  "
        "Width = magnitude of contribution."
    )

# ── Tab 3: Plain-language summary ─────────────────────────────────────────────
with tab_plain:
    st.markdown(f"### Patient Summary")

    pos_feats = sorted(
        [(FEATURES[i], shap_local[i]) for i in range(len(FEATURES)) if shap_local[i] > 0],
        key=lambda x: -x[1],
    )
    neg_feats = sorted(
        [(FEATURES[i], shap_local[i]) for i in range(len(FEATURES)) if shap_local[i] < 0],
        key=lambda x: x[1],
    )

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("#### 🔴 Factors increasing risk")
        if pos_feats:
            for feat, sv in pos_feats[:5]:
                val = patient.get(feat, "N/A")
                pct = min(abs(sv) / max(abs(shap_local)) * 100, 100)
                st.markdown(f"""
<div style="margin:6px 0; padding:10px 14px; background:#fef2f2;
            border-left:4px solid #ef4444; border-radius:6px;">
  <div style="font-weight:600; color:#991b1b;">{FEATURE_LABELS[feat]}</div>
  <div style="font-size:0.85rem; color:#6b7280; margin:2px 0;">
    Value: <b>{val}</b> — {FEATURE_TOOLTIPS[feat][:60]}…
  </div>
  <div style="background:#fca5a5; height:6px; border-radius:3px; width:{pct:.0f}%; margin-top:6px;"></div>
</div>
""", unsafe_allow_html=True)
        else:
            st.success("No features significantly increasing risk.")

    with col_b:
        st.markdown("#### 🟢 Factors decreasing risk")
        if neg_feats:
            for feat, sv in neg_feats[:5]:
                val = patient.get(feat, "N/A")
                pct = min(abs(sv) / max(abs(shap_local)) * 100, 100)
                st.markdown(f"""
<div style="margin:6px 0; padding:10px 14px; background:#f0fdf4;
            border-left:4px solid #22c55e; border-radius:6px;">
  <div style="font-weight:600; color:#166534;">{FEATURE_LABELS[feat]}</div>
  <div style="font-size:0.85rem; color:#6b7280; margin:2px 0;">
    Value: <b>{val}</b> — {FEATURE_TOOLTIPS[feat][:60]}…
  </div>
  <div style="background:#86efac; height:6px; border-radius:3px; width:{pct:.0f}%; margin-top:6px;"></div>
</div>
""", unsafe_allow_html=True)
        else:
            st.warning("No features significantly decreasing risk.")

    st.markdown("---")
    top_feat = pos_feats[0][0] if pos_feats else (neg_feats[0][0] if neg_feats else None)
    if top_feat:
        st.markdown(
            f"**Key driver:** The most influential factor for this patient is "
            f"**{FEATURE_LABELS[top_feat]}** "
            f"({'increasing' if pos_feats and pos_feats[0][0]==top_feat else 'decreasing'} "
            f"their risk score).  \n"
            f"*{FEATURE_TOOLTIPS[top_feat]}*"
        )

    st.markdown("---")
    st.warning(
        "**Clinical disclaimer:** SHAP explanations are statistical attributions from "
        "a machine learning model trained on retrospective data. They are not a "
        "substitute for clinical judgement.",
        icon="⚠️",
    )
