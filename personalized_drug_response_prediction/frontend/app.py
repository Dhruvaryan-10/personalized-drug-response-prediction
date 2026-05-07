import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
from src.recommendation.recommend import recommend

st.set_page_config(page_title="DrugRec AI", layout="wide")
st.markdown("""
<style>
.sidebar .sidebar-content {
    background-color: #0e1a2b;
}

.card {
    background-color: #f8fafc;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 2px 8px rgba(0,0,0,0.05);
}

.metric-card {
    background-color: #ffffff;
    padding: 15px;
    border-radius: 12px;
    text-align: center;
    border: 1px solid #eee;
}

.rank-card {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #eee;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)
st.sidebar.title("🧬 DrugRec AI")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "Recommendations", "Model Insights", "Explainability"]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "AI system for predicting drug effectiveness using multi-omics data."
)
st.title("Welcome to Drug Recommendation AI")
st.caption("Leverage multi-omics data and ML to identify effective drugs")
col_left, col_right = st.columns([1, 2])

with col_left:
    st.markdown("### 🔍 Select Condition")

    condition = st.selectbox(
        "Condition Type",
        ["Lung-related", "Breast-related", "General"]
    )

    condition_map = {
        "Lung-related": "A549",
        "Breast-related": "MCF7",
        "General": "A375"
    }

    top_n = st.slider("Number of Recommendations", 3, 10, 5)

    run = st.button("🚀 Generate Recommendations")

with col_right:

    if run:
        results = recommend()
        selected = condition_map[condition]
        filtered = results[results["Cell Line"] == selected]
        top_results = filtered.head(top_n)

        c1, c2, c3, c4 = st.columns(4)

        c1.markdown(f"""
        <div class="metric-card">
        <h4>Total Drugs</h4>
        <h2>{len(filtered)}</h2>
        </div>
        """, unsafe_allow_html=True)

        c2.markdown(f"""
        <div class="metric-card">
        <h4>Best IC50</h4>
        <h2>{top_results['Predicted IC50'].min():.2f}</h2>
        </div>
        """, unsafe_allow_html=True)

        c3.markdown(f"""
        <div class="metric-card">
        <h4>Average IC50</h4>
        <h2>{top_results['Predicted IC50'].mean():.2f}</h2>
        </div>
        """, unsafe_allow_html=True)

        c4.markdown(f"""
        <div class="metric-card">
        <h4>Model</h4>
        <h2>LightGBM</h2>
        </div>
        """, unsafe_allow_html=True)

if run:

    col1, col2 = st.columns([1, 1.5])

    with col1:
        st.subheader(f"Top {top_n} Drugs")

        for i, (_, row) in enumerate(top_results.iterrows(), 1):
            st.markdown(f"""
            <div class="rank-card">
            <b>🏆 Rank {i}: {row['Drug']}</b><br>
            IC50: {row['Predicted IC50']:.2f}
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.subheader("📊 Drug Comparison")

        chart_data = top_results.set_index("Drug")["Predicted IC50"]
        st.bar_chart(chart_data)

    st.subheader("📋 Full Results")
    st.dataframe(filtered, use_container_width=True)
    st.subheader("🧠 Model Insights (Feature Importance)")

    st.info("SHAP feature importance will appear here")

    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Results",
        csv,
        "drug_results.csv",
        "text/csv"
    )
st.markdown("---")
st.caption("⚡ Built with LightGBM + SHAP | Precision Medicine AI")