"""
Home.py — CVD Risk Intelligence Landing Page
=============================================
Run with:  streamlit run app/Home.py
"""

import sys
from pathlib import Path

# Make utils importable from every page
sys.path.insert(0, str(Path(__file__).parent))

import streamlit as st
from utils import GLOBAL_CSS, load_artifacts, load_models, page_config

page_config("Home")
st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
            padding: 40px 36px; border-radius: 16px; margin-bottom: 28px;">
  <h1 style="color:#fff; margin:0; font-size:2.4rem;">
    🫀 CVD Risk Intelligence
  </h1>
  <p style="color:#93c5fd; margin:8px 0 0; font-size:1.1rem;">
    Cost-aware · Cross-cohort generalizable · Interpretable
  </p>
  <p style="color:#cbd5e1; margin:12px 0 0; max-width:680px; font-size:0.95rem; line-height:1.6;">
    Early detection of cardiovascular disease using the UCI Heart Disease
    cohorts (Cleveland, Hungarian, Switzerland, VA Long Beach).
    Navigate the pages above to explore prediction, interpretability,
    cost-aware screening, and cross-cohort validation.
  </p>
</div>
""", unsafe_allow_html=True)

# ── Status panel ──────────────────────────────────────────────────────────────
models    = load_models()
artifacts = load_artifacts()

col_ok, col_warn = st.columns([3, 1])
with col_ok:
    if models and artifacts:
        st.success("**Models and artifacts loaded.** All pages are ready.", icon="✅")
    else:
        st.error(
            "**Models not found.** Run `python train.py` from the project root, "
            "then refresh this page.",
            icon="🚨",
        )

# ── Feature cards ─────────────────────────────────────────────────────────────
st.markdown("### What you can explore")

c1, c2, c3, c4, c5 = st.columns(5)

cards = [
    ("🔮", "Predict",       "1_Predict",
     "Enter patient data and get a calibrated CVD risk probability "
     "with a threshold you control."),
    ("🧠", "Explain",       "2_Explain",
     "See global feature importance and a personalised SHAP "
     "explanation for the current patient."),
    ("💰", "Cost-Optimize", "3_Cost_Optimize",
     "Set a testing budget and discover the optimal subset of "
     "clinical tests — with or without same-visit constraints."),
    ("📊", "Validate",      "4_Validate",
     "ROC curves, calibration plots, and metrics across all four "
     "geographic cohorts to quantify generalisation."),
    ("📋", "Reproduce",     "5_Reproduce",
     "Random seed, split details, library versions, and a "
     "downloadable mini-paper summary."),
]

for col, (icon, title, page, desc) in zip([c1, c2, c3, c4, c5], cards):
    with col:
        st.markdown(f"""
<div style="background:#f8fafc; border:1px solid #e2e8f0; border-radius:12px;
            padding:18px 14px; height:100%;">
  <div style="font-size:2rem;">{icon}</div>
  <div style="font-weight:700; font-size:1rem; margin:8px 0 6px;">{title}</div>
  <div style="font-size:0.82rem; color:#64748b; line-height:1.5;">{desc}</div>
</div>
""", unsafe_allow_html=True)

# ── Key innovation callout ────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### Project Innovation")

col_a, col_b, col_c = st.columns(3)
with col_a:
    st.markdown("""
**🏥 Four Cohorts, One Model**

Trained on Cleveland (n=303), validated externally on Hungarian, Switzerland,
and VA Long Beach — exposing real-world dataset shift that single-site
studies miss.
""")
with col_b:
    st.markdown("""
**💲 Cost-Aware Feature Selection**

Uses actual Ontario Health Insurance Program pricing. The app picks the
*highest-value* clinical tests for your budget — including group discounts
and same-visit (immediate) constraints.
""")
with col_c:
    st.markdown("""
**🔬 Interpretable by Design**

Every prediction is backed by SHAP values: a mathematically rigorous
decomposition that tells clinicians *which* factors drove the risk score,
not just *what* the score is.
""")

# ── Cohort summary ────────────────────────────────────────────────────────────
if artifacts:
    metrics, *_ = artifacts
    st.markdown("---")
    st.markdown("### Cross-Cohort Performance at a Glance  *(XGBoost)*")
    rows = []
    for cohort, m in metrics.items():
        xm = m["xgboost"]
        rows.append({
            "Cohort": cohort,
            "N":      xm["n_samples"],
            "% Positive": f"{100*xm['n_positive']/max(xm['n_samples'],1):.0f}%",
            "AUC":        f"{xm['auc']:.3f}",
            "F1":         f"{xm['f1']:.3f}",
            "Sensitivity": f"{xm['sensitivity']:.3f}",
            "Specificity": f"{xm['specificity']:.3f}",
        })
    import pandas as pd
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Data: UCI Heart Disease Repository (Detrano et al., 1989).  "
    "Cost metadata: Peter Turney, Ontario Health Insurance Program (1995).  "
    "**For research and demonstration purposes only — not a clinical tool.**"
)
