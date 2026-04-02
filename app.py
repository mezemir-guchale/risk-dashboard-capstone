"""Streamlit dashboard for Enterprise Risk Management.

Run with: streamlit run app.py

This dashboard provides interactive views into enterprise risk data:
- Risk Overview: KPIs and summary metrics
- Risk Heatmap: Interactive likelihood x impact matrix
- Monte Carlo Simulation: Loss distribution analysis
- Trends: Time-series risk analysis
- Department Drill-down: Comparative analysis
"""

import sys
import os
from pathlib import Path

project_root = str(Path(__file__).resolve().parent)
sys.path.insert(0, project_root)

import numpy as np
import pandas as pd

try:
    import streamlit as st
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False

from src.utils.config import Config
from src.data.generate_dataset import generate_risk_events
from src.analysis.risk_engine import (
    compute_risk_scores,
    build_risk_heatmap,
    analyze_trends,
    aggregate_by_category,
    aggregate_by_department,
    compute_risk_summary,
)
from src.analysis.monte_carlo import MonteCarloSimulator


def load_data():
    """Load or generate risk data."""
    config = Config(os.path.join(project_root, "configs", "config.yaml"))
    raw_path = config.get_path("data", "raw_path")

    if Path(raw_path).exists():
        df = pd.read_csv(raw_path)
        df["event_date"] = pd.to_datetime(df["event_date"])
    else:
        df = generate_risk_events()

    df = compute_risk_scores(df)
    return df


def main():
    if not STREAMLIT_AVAILABLE:
        print("Streamlit not installed. Run 'pip install streamlit' to use the dashboard.")
        print("Use 'python scripts/run_pipeline.py' for static reports instead.")
        return

    st.set_page_config(page_title="Enterprise Risk Dashboard", layout="wide", page_icon="📊")
    st.title("Enterprise Risk Management Dashboard")
    st.markdown("**Comprehensive risk analysis for financial services**")

    # Load data
    df = load_data()

    # Sidebar navigation
    page = st.sidebar.selectbox(
        "Navigate",
        ["Risk Overview", "Risk Heatmap", "Monte Carlo Simulation", "Trends", "Department Drill-down"],
    )

    if page == "Risk Overview":
        render_overview(df)
    elif page == "Risk Heatmap":
        render_heatmap(df)
    elif page == "Monte Carlo Simulation":
        render_monte_carlo(df)
    elif page == "Trends":
        render_trends(df)
    elif page == "Department Drill-down":
        render_departments(df)


def render_overview(df):
    """Render the Risk Overview page."""
    st.header("Risk Overview")
    summary = compute_risk_summary(df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Risk Events", f"{summary['total_events']}")
    col2.metric("Total Actual Loss", f"${summary['total_actual_loss']:,.0f}")
    col3.metric("Open Risks", f"{summary['open_risks']}")
    col4.metric("Mitigation Rate", f"{summary['mitigated_pct']:.0%}")

    st.subheader("Severity Distribution")
    sev_df = pd.DataFrame(
        list(summary["severity_distribution"].items()),
        columns=["Severity", "Count"],
    )
    st.bar_chart(sev_df.set_index("Severity"))

    st.subheader("Category Distribution")
    cat_df = pd.DataFrame(
        list(summary["category_distribution"].items()),
        columns=["Category", "Count"],
    )
    st.bar_chart(cat_df.set_index("Category"))

    st.subheader("Recent Risk Events")
    st.dataframe(df.sort_values("event_date", ascending=False).head(20))


def render_heatmap(df):
    """Render the Risk Heatmap page."""
    st.header("Risk Heatmap")
    heatmap_data = build_risk_heatmap(df)

    st.subheader("Likelihood x Impact Matrix (Event Count)")
    count_matrix = heatmap_data["count_matrix"]

    # Display as styled table
    styled = count_matrix.style.background_gradient(cmap="RdYlGn_r")
    st.dataframe(styled)

    st.subheader("Likelihood x Impact Matrix (Total Loss)")
    loss_matrix = heatmap_data["loss_matrix"]
    styled_loss = loss_matrix.style.background_gradient(cmap="Reds").format("${:,.0f}")
    st.dataframe(styled_loss)


def render_monte_carlo(df):
    """Render the Monte Carlo Simulation page."""
    st.header("Monte Carlo Simulation")

    n_sims = st.sidebar.slider("Number of Simulations", 1000, 50000, 10000, 1000)

    mc = MonteCarloSimulator(n_simulations=n_sims)
    mc.fit(df)
    mc.simulate()

    stats = mc.get_statistics()
    var_results = mc.get_var([0.90, 0.95, 0.99])
    es_results = mc.get_expected_shortfall([0.90, 0.95, 0.99])

    col1, col2, col3 = st.columns(3)
    col1.metric("Mean Annual Loss", f"${stats['mean']:,.0f}")
    col2.metric("VaR (95%)", f"${var_results[0.95]:,.0f}")
    col3.metric("ES (95%)", f"${es_results[0.95]:,.0f}")

    st.subheader("Loss Distribution")
    loss_df = pd.DataFrame({"Annual Loss": mc.results["total_losses"]})
    st.bar_chart(loss_df["Annual Loss"].value_counts(bins=50).sort_index())

    st.subheader("Value at Risk Summary")
    var_df = pd.DataFrame([
        {"Confidence": f"{cl:.0%}", "VaR": f"${v:,.0f}", "ES": f"${es_results[cl]:,.0f}"}
        for cl, v in var_results.items()
    ])
    st.table(var_df)


def render_trends(df):
    """Render the Trends page."""
    st.header("Risk Trends")
    trends = analyze_trends(df)

    st.subheader("Event Count Over Time")
    event_trend = trends["event_trend"]
    st.line_chart(event_trend.set_index("period")["event_count"])

    st.subheader("Loss Trend Over Time")
    loss_trend = trends["loss_trend"]
    st.bar_chart(loss_trend.set_index("period")["total_loss"])

    st.subheader("Severity Trend")
    sev = trends["severity_over_time"]
    st.area_chart(sev)


def render_departments(df):
    """Render the Department Drill-down page."""
    st.header("Department Drill-down")

    dept_agg = aggregate_by_department(df)

    st.subheader("Department Risk Summary")
    st.dataframe(dept_agg.style.format({
        "total_actual_loss": "${:,.0f}",
        "avg_actual_loss": "${:,.0f}",
        "total_potential_loss": "${:,.0f}",
        "pct_high_critical": "{:.1%}",
        "pct_mitigated": "{:.1%}",
    }))

    selected_dept = st.selectbox("Select Department", df["department"].unique())
    dept_data = df[df["department"] == selected_dept]

    col1, col2, col3 = st.columns(3)
    col1.metric("Events", len(dept_data))
    col2.metric("Total Loss", f"${dept_data['actual_loss'].sum():,.0f}")
    col3.metric("Avg Risk Score", f"{dept_data['risk_score'].mean():.1f}")

    st.subheader(f"Risk Events for {selected_dept}")
    st.dataframe(dept_data.sort_values("actual_loss", ascending=False))


if __name__ == "__main__":
    main()
