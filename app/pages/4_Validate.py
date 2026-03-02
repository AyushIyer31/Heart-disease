"""
4_Validate.py — Cross-Cohort Generalization / Validation Page
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from utils import (
    ARTIFACTS_DIR, COHORT_COLORS, GLOBAL_CSS, load_artifacts,
    not_trained_warning, page_config,
)

page_config("Validate")
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
st.title("📊 Generalization & Validation")
st.caption(
    "Model trained on Cleveland; evaluated on Hungarian, Switzerland, and VA Long Beach. "
    "Real-world performance across geographic cohorts — the gold standard for clinical AI."
)

# ── Guard ─────────────────────────────────────────────────────────────────────
arts = load_artifacts()
if arts is None:
    not_trained_warning()
    st.stop()
metrics, roc_data, shap_importance, cost_curve_data, metadata = arts

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab_roc, tab_metrics, tab_calib, tab_shift = st.tabs([
    "📈 ROC Curves",
    "📋 Metrics Table",
    "🎯 Calibration",
    "🔬 Dataset Shift",
])

# ── Tab 1: ROC Curves ─────────────────────────────────────────────────────────
with tab_roc:
    st.markdown("**XGBoost ROC curves — trained on Cleveland, tested on all four cohorts.**")

    fig = go.Figure()
    for cohort, rd in roc_data.items():
        color = COHORT_COLORS.get(cohort, "#888")
        fig.add_trace(go.Scatter(
            x=rd["fpr"], y=rd["tpr"],
            mode="lines",
            name=f"{cohort}  (AUC = {rd['auc']:.3f})",
            line=dict(color=color, width=2.5),
            hovertemplate=f"<b>{cohort}</b><br>FPR: %{{x:.3f}}<br>TPR: %{{y:.3f}}<extra></extra>",
        ))

    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode="lines",
        line=dict(color="lightgray", dash="dash", width=1),
        showlegend=False, hoverinfo="none",
    ))

    fig.update_layout(
        height=500,
        xaxis=dict(title="False Positive Rate", range=[0, 1], showgrid=True, gridcolor="#f1f5f9"),
        yaxis=dict(title="True Positive Rate",  range=[0, 1], showgrid=True, gridcolor="#f1f5f9"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="center", x=0.5),
        margin=dict(l=0, r=0, t=10, b=80),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(size=13),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "The Cleveland curve (blue) uses the **held-out test split** (20% of Cleveland data). "
        "All other cohorts are **fully external** — the model has never seen any of their data.",
        icon="ℹ️",
    )

# ── Tab 2: Metrics Table ──────────────────────────────────────────────────────
with tab_metrics:
    st.markdown("**Comprehensive metrics at 0.5 threshold.**")

    rows = []
    for cohort, m in metrics.items():
        for model_name, vals in m.items():
            rows.append({
                "Cohort":      cohort,
                "Model":       "XGBoost" if "xgb" in model_name else "Logistic Reg.",
                "N":           vals["n_samples"],
                "Prevalence":  f"{vals['n_positive']/max(vals['n_samples'],1)*100:.0f}%",
                "AUC":         f"{vals['auc']:.3f}",
                "F1":          f"{vals['f1']:.3f}",
                "Sensitivity": f"{vals['sensitivity']:.3f}",
                "Specificity": f"{vals['specificity']:.3f}",
                "Accuracy":    f"{vals['accuracy']:.3f}",
            })

    df_m = pd.DataFrame(rows)

    # Style: highlight XGBoost rows
    def highlight_xgb(row):
        return ["background-color: #eff6ff" if row["Model"] == "XGBoost"
                else "" for _ in row]

    st.dataframe(
        df_m.style.apply(highlight_xgb, axis=1),
        use_container_width=True,
        hide_index=True,
    )

    # Mini comparison chart
    st.markdown("---")
    st.markdown("**AUC comparison: XGBoost vs Logistic Regression by cohort**")

    cohorts_list = list(metrics.keys())
    xgb_aucs = [metrics[c]["xgboost"]["auc"]             for c in cohorts_list]
    lr_aucs  = [metrics[c]["logistic_regression"]["auc"] for c in cohorts_list]

    fig2 = go.Figure()
    fig2.add_trace(go.Bar(
        name="XGBoost",
        x=cohorts_list, y=xgb_aucs,
        marker_color="#2196F3",
        text=[f"{v:.3f}" for v in xgb_aucs],
        textposition="outside",
    ))
    fig2.add_trace(go.Bar(
        name="Logistic Regression",
        x=cohorts_list, y=lr_aucs,
        marker_color="#E91E63",
        text=[f"{v:.3f}" for v in lr_aucs],
        textposition="outside",
    ))
    fig2.update_layout(
        barmode="group", height=340,
        yaxis=dict(title="ROC-AUC", range=[0.4, 1.05],
                   showgrid=True, gridcolor="#f1f5f9"),
        legend=dict(orientation="h", y=1.1),
        margin=dict(l=0, r=0, t=40, b=40),
        plot_bgcolor="white", paper_bgcolor="white",
        font=dict(size=12),
    )
    st.plotly_chart(fig2, use_container_width=True)

# ── Tab 3: Calibration ────────────────────────────────────────────────────────
with tab_calib:
    st.markdown(
        "**Reliability (calibration) plots.** A perfectly calibrated model follows "
        "the dashed diagonal: a predicted probability of 70% means 70% of those "
        "patients actually have disease."
    )

    calib_img = ARTIFACTS_DIR / "calibration.png"
    if calib_img.exists():
        st.image(str(calib_img), use_container_width=True)
    else:
        st.warning("Calibration plot not found. Re-run `python train.py`.")

    st.markdown("""
**How to read this:**
- Points **above** the diagonal → the model *underestimates* risk (conservative).
- Points **below** the diagonal → the model *overestimates* risk (overconfident).
- We apply **isotonic regression calibration** (CalibratedClassifierCV) so the
  model output is a genuine probability, not just a score.
""")

# ── Tab 4: Dataset Shift ──────────────────────────────────────────────────────
with tab_shift:
    st.markdown("### Why External Validation Matters in Clinical AI")
    st.markdown("""
Most published ML studies report performance on **the same institution's data** used for
training. This inflates apparent accuracy — the model learns site-specific quirks
(equipment, referral patterns, local demographics) instead of generalizable signal.

#### The four cohorts in this dataset come from very different settings:

| Cohort | Institution | Country | Prevalence |
|--------|-------------|---------|------------|
| Cleveland | Cleveland Clinic Foundation | 🇺🇸 USA | ~54% |
| Hungarian | Hungarian Institute of Cardiology | 🇭🇺 Hungary | ~36% |
| Switzerland | University Hospital Zurich | 🇨🇭 Switzerland | ~93% |
| VA Long Beach | VA Medical Center Long Beach | 🇺🇸 USA | ~75% |

#### What causes dataset shift?

1. **Population shift** — Different age, sex, and co-morbidity distributions across
   countries and healthcare systems.

2. **Label shift** — Switzerland and VA skew heavily toward referred (sick) patients,
   inflating prevalence; Cleveland includes more community screenings.

3. **Feature measurement drift** — ECG equipment, laboratory reference ranges,
   and imaging protocols varied between institutions in the 1980s.

4. **Missing data patterns** — Switzerland and VA have far more missing values
   for features like `ca` and `thal` than Cleveland.

#### Implications for model deployment

- An AUC of 0.90 on Cleveland does **not** guarantee good performance in Budapest
  or Long Beach without re-validation and possibly re-calibration.
- Isotonic calibration trained on Cleveland may be suboptimal on external cohorts —
  site-specific calibration is best practice.
- Missing features (e.g., `ca = NaN`) are imputed using Cleveland training medians,
  which may not reflect the external cohort's distributions.

#### What this demo does right

✅ Reports performance separately on every external cohort
✅ Applies calibration and measures reliability on each site
✅ Uses only Cleveland data for fitting (imputer, scaler, model)
✅ Flags the gap between train-site and external AUC transparently
""")

    # Show performance gap bar chart
    st.markdown("---")
    st.markdown("**Performance degradation from train site (Cleveland) to external cohorts**")

    cleveland_auc = metrics.get("Cleveland", {}).get("xgboost", {}).get("auc", 0)
    gap_rows = []
    for cohort, m in metrics.items():
        if cohort == "Cleveland":
            continue
        ext_auc = m["xgboost"]["auc"]
        gap_rows.append({"Cohort": cohort,
                          "External AUC": ext_auc,
                          "Gap vs Cleveland": cleveland_auc - ext_auc})

    if gap_rows:
        df_gap = pd.DataFrame(gap_rows)
        fig3 = go.Figure()
        colors_g = [COHORT_COLORS.get(r["Cohort"], "#888") for r in gap_rows]
        fig3.add_trace(go.Bar(
            x=[r["Cohort"] for r in gap_rows],
            y=[r["Gap vs Cleveland"] for r in gap_rows],
            marker_color=colors_g,
            text=[f"Δ = {r['Gap vs Cleveland']:+.3f}" for r in gap_rows],
            textposition="outside",
        ))
        fig3.add_hline(y=0, line_color="gray", line_dash="dot")
        fig3.update_layout(
            height=300,
            yaxis_title="AUC drop vs Cleveland",
            margin=dict(l=0, r=0, t=10, b=40),
            plot_bgcolor="white", paper_bgcolor="white",
            font=dict(size=12),
        )
        st.plotly_chart(fig3, use_container_width=True)
        st.caption(
            "Negative gap (bar below 0) means the external cohort actually "
            "achieved *higher* AUC — often because that cohort has higher "
            "disease prevalence (easier separation task)."
        )
