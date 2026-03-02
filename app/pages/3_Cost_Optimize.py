"""
3_Cost_Optimize.py — Cost-Aware Screening Page
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils import (
    ARTIFACTS_DIR, DEMO_PATIENT_HIGH, FEATURE_COSTS, FEATURE_DELAY,
    FEATURE_EXPENSE, FEATURE_GROUP, FEATURE_LABELS, FEATURE_TOOLTIPS,
    FEATURES, GLOBAL_CSS, compute_effective_cost, greedy_feature_selection,
    load_artifacts, load_models, not_trained_warning, page_config,
    risk_tier, run_prediction,
)

page_config("Cost-Optimize")
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
st.title("💰 Cost-Aware Screening")
st.caption(
    "Select a testing budget and same-visit constraint. "
    "The app greedily picks the highest-value clinical tests, accounting for group discounts, "
    "then predicts CVD risk using only those tests."
)

# ── Guard ─────────────────────────────────────────────────────────────────────
result   = load_models()
arts     = load_artifacts()
if result is None or arts is None:
    not_trained_warning()
    st.stop()
xgb_cal, lr_cal, imputer, xgb_raw = result
metrics, roc_data, shap_importance, cost_curve_data, metadata = arts

# ── Patient ────────────────────────────────────────────────────────────────────
patient = st.session_state.get("patient", DEMO_PATIENT_HIGH)
if "patient" not in st.session_state:
    st.info("Using **High-Risk Demo Patient**. Go to Predict to enter your own.", icon="ℹ️")

# ── Sidebar controls ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 💰 Budget & Constraints")
    budget = st.slider(
        "Testing budget (CAD $)",
        min_value=0, max_value=500, value=200, step=5,
        help="Total amount available for diagnostic tests (Canadian dollars, 1995 pricing).",
    )
    immediate_only = st.toggle(
        "Same-visit results only",
        value=False,
        help=(
            "When ON, only tests with immediate results are considered "
            "(blood tests requiring lab processing are excluded)."
        ),
    )
    st.markdown("---")
    st.markdown("**Group discounts**")
    st.caption(
        "Some tests share common procedure costs.  \n"
        "Group A: Chol + FBS  \n"
        "Group B: MaxHR + Thal  \n"
        "Group C: ExAngina + OldPeak + Slope  \n"
        "Once one test in a group is ordered, the rest are heavily discounted."
    )
    st.markdown("---")
    full_cost = compute_effective_cost(FEATURES)
    st.metric("Full panel cost", f"${full_cost:.2f} CAD")

# ── Greedy selection ──────────────────────────────────────────────────────────
selected, effective_cost = greedy_feature_selection(
    shap_importance, budget, immediate_only=immediate_only
)
excluded = [f for f in FEATURES if f not in selected]

# ── Predict with selected features only ──────────────────────────────────────
if selected:
    patient_partial = {f: patient.get(f, np.nan) for f in FEATURES}
    for f in excluded:
        patient_partial[f] = np.nan
    prob_partial, X_partial = run_prediction(patient_partial, xgb_cal, imputer)
    tier_partial, color_partial = risk_tier(prob_partial)
else:
    prob_partial  = 0.5
    tier_partial  = "—"
    color_partial = "#94a3b8"

# Full prediction for comparison
prob_full, _ = run_prediction(patient, xgb_cal, imputer)
tier_full, color_full = risk_tier(prob_full)

# ── Summary metrics ───────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Budget",          f"${budget} CAD")
c2.metric("Effective spend", f"${effective_cost:.2f} CAD")
c3.metric("Tests selected",  f"{len(selected)} / {len(FEATURES)}")
c4.metric("Budget used",     f"{effective_cost/max(budget,1)*100:.0f}%")

st.markdown("---")
col_left, col_right = st.columns([1, 1])

# ── Feature selection table ───────────────────────────────────────────────────
with col_left:
    st.markdown("#### 📋 Test Selection")

    rows = []
    for feat in FEATURES:
        full, disc = FEATURE_EXPENSE[feat]
        grp  = FEATURE_GROUP.get(feat, "—")
        paid = feat in selected
        delay = FEATURE_DELAY[feat]
        rows.append({
            "Test":       FEATURE_LABELS[feat],
            "Cost ($)":  f"{FEATURE_COSTS[feat]:.2f}",
            "Delay":     "🕐 Immediate" if delay == "immediate" else "🧪 Lab",
            "Group":     grp,
            "Selected":  "✅" if paid else ("🚫 Excluded" if not immediate_only or delay == "delayed" else "⏩ Skipped"),
            "Importance": f"{shap_importance.get(feat, 0):.3f}",
        })
    df_table = pd.DataFrame(rows)
    st.dataframe(df_table, use_container_width=True, hide_index=True,
                 column_config={
                     "Selected": st.column_config.TextColumn(width="small"),
                 })

# ── Risk comparison ───────────────────────────────────────────────────────────
with col_right:
    st.markdown("#### 🔮 Prediction Comparison")

    st.markdown(f"""
<div style="display:flex; gap:16px; margin-bottom:16px;">
  <div style="flex:1; background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px;
              padding:16px; text-align:center;">
    <div style="font-size:0.8rem; color:#64748b; margin-bottom:4px;">
      Full panel (${compute_effective_cost(FEATURES):.0f})
    </div>
    <div style="font-size:2rem; font-weight:700; color:{color_full};">
      {prob_full*100:.1f}%
    </div>
    <div style="font-size:0.9rem; font-weight:600; color:{color_full};">
      {tier_full} Risk
    </div>
  </div>
  <div style="flex:1; background:#f8fafc; border:2px solid {color_partial}; border-radius:12px;
              padding:16px; text-align:center;">
    <div style="font-size:0.8rem; color:#64748b; margin-bottom:4px;">
      Budget panel (${effective_cost:.0f})
    </div>
    <div style="font-size:2rem; font-weight:700; color:{color_partial};">
      {prob_partial*100:.1f}%
    </div>
    <div style="font-size:0.9rem; font-weight:600; color:{color_partial};">
      {tier_partial} Risk
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

    delta_prob = abs(prob_partial - prob_full) * 100
    if delta_prob < 5:
        st.success(
            f"Budget panel agrees closely with full panel "
            f"(Δ = {delta_prob:.1f} pp). "
            f"Selected tests capture most predictive signal.",
            icon="✅",
        )
    elif delta_prob < 15:
        st.warning(
            f"Moderate difference (Δ = {delta_prob:.1f} pp). "
            f"Adding more budget would improve accuracy.",
            icon="⚠️",
        )
    else:
        st.error(
            f"Large difference (Δ = {delta_prob:.1f} pp). "
            f"Critical tests are missing — increase budget.",
            icon="🚨",
        )

    if excluded:
        st.markdown("**Missing tests and impact:**")
        miss_rows = [{
            "Test": FEATURE_LABELS[f],
            "Importance": f"{shap_importance.get(f,0):.3f}",
            "Cost": f"${FEATURE_COSTS[f]:.2f}",
        } for f in excluded]
        st.dataframe(pd.DataFrame(miss_rows), hide_index=True,
                     use_container_width=True)

# ── Performance vs cost curve ─────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 📈 Performance vs. Testing Budget")
st.caption(
    "Precomputed AUC at each budget level (greedy selection, retrained mini-model). "
    "Use this to find the *knee* — where additional spend yields diminishing returns."
)

curve_all = cost_curve_data.get("all_features", [])
curve_imm = cost_curve_data.get("immediate_only", [])

fig = go.Figure()

if curve_all:
    fig.add_trace(go.Scatter(
        x=[d["budget"] for d in curve_all],
        y=[d["auc"]    for d in curve_all],
        mode="lines", name="All features",
        line=dict(color="#2196F3", width=2),
        hovertemplate="Budget: $%{x}<br>AUC: %{y:.3f}<extra>All features</extra>",
    ))

if curve_imm:
    fig.add_trace(go.Scatter(
        x=[d["budget"] for d in curve_imm],
        y=[d["auc"]    for d in curve_imm],
        mode="lines", name="Immediate-only features",
        line=dict(color="#22c55e", width=2, dash="dash"),
        hovertemplate="Budget: $%{x}<br>AUC: %{y:.3f}<extra>Immediate-only</extra>",
    ))

# Mark current budget
fig.add_vline(x=budget, line_dash="dot", line_color="#ef4444",
              annotation_text=f"Current: ${budget}",
              annotation_font_color="#ef4444")

# Full-model reference
full_auc = metrics.get("Cleveland", {}).get("xgboost", {}).get("auc", 0)
if full_auc:
    fig.add_hline(y=full_auc, line_dash="dot", line_color="gray",
                  annotation_text=f"Full model AUC = {full_auc:.3f}",
                  annotation_position="bottom right")

fig.update_layout(
    height=380,
    xaxis_title="Testing Budget (CAD $)",
    yaxis_title="ROC-AUC",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=0, r=0, t=30, b=40),
    plot_bgcolor="white", paper_bgcolor="white",
    font=dict(size=12),
    yaxis=dict(range=[0.45, 1.0]),
)
fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9")
fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9")
st.plotly_chart(fig, use_container_width=True)

# ── High-value tests callout ───────────────────────────────────────────────────
st.markdown("---")
st.markdown("#### 💡 Highest-Value Tests")
sorted_by_ratio = sorted(
    FEATURES,
    key=lambda f: shap_importance.get(f, 0) / max(FEATURE_COSTS[f], 0.01),
    reverse=True,
)
val_rows = [{
    "Rank": i + 1,
    "Test": FEATURE_LABELS[f],
    "SHAP Importance": f"{shap_importance.get(f,0):.3f}",
    "Cost (CAD $)": f"{FEATURE_COSTS[f]:.2f}",
    "Value Ratio": f"{shap_importance.get(f,0)/max(FEATURE_COSTS[f],0.01):.4f}",
    "Delay": "Immediate" if FEATURE_DELAY[f] == "immediate" else "Lab (delayed)",
} for i, f in enumerate(sorted_by_ratio[:8])]
st.dataframe(pd.DataFrame(val_rows), hide_index=True, use_container_width=True)
st.caption(
    "Value Ratio = SHAP Importance ÷ Cost. Features with high importance "
    "and low cost are most efficient for budget-constrained screening."
)
