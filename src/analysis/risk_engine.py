"""Risk analysis engine: scoring, heatmaps, trends, and aggregation."""

import numpy as np
import pandas as pd

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


# Severity weights for risk scoring
SEVERITY_WEIGHTS = {
    "Low": 1,
    "Medium": 3,
    "High": 7,
    "Critical": 10,
}


def compute_risk_scores(df):
    """Compute composite risk scores for each event.

    Risk score = likelihood x impact x severity_weight x (1 - control_effectiveness/5)

    Args:
        df: Risk events DataFrame.

    Returns:
        DataFrame with additional risk score columns.
    """
    result = df.copy()

    result["severity_weight"] = result["severity"].map(SEVERITY_WEIGHTS)
    result["residual_factor"] = 1 - (result["control_effectiveness"] / 5) * 0.6
    result["composite_score"] = (
        result["likelihood"]
        * result["impact"]
        * result["severity_weight"]
        * result["residual_factor"]
    ).round(2)

    # Normalized score (0-100 scale)
    max_possible = 5 * 5 * 10 * 1.0
    result["normalized_score"] = (result["composite_score"] / max_possible * 100).clip(0, 100).round(1)

    logger.info(f"Risk scores computed. Mean: {result['normalized_score'].mean():.1f}, "
                f"Max: {result['normalized_score'].max():.1f}")

    return result


def build_risk_heatmap(df):
    """Build a likelihood x impact risk heatmap matrix.

    Args:
        df: Risk events DataFrame with likelihood and impact columns.

    Returns:
        Dict with heatmap matrix, labels, and event counts.
    """
    # Count events per likelihood-impact cell
    heatmap = pd.crosstab(
        df["impact"],
        df["likelihood"],
        values=df["actual_loss"],
        aggfunc="sum",
    ).fillna(0)

    # Ensure all cells exist (1-5 x 1-5)
    for i in range(1, 6):
        if i not in heatmap.index:
            heatmap.loc[i] = 0
        if i not in heatmap.columns:
            heatmap[i] = 0
    heatmap = heatmap.sort_index(ascending=False)
    heatmap = heatmap[sorted(heatmap.columns)]

    count_matrix = pd.crosstab(df["impact"], df["likelihood"]).fillna(0)
    for i in range(1, 6):
        if i not in count_matrix.index:
            count_matrix.loc[i] = 0
        if i not in count_matrix.columns:
            count_matrix[i] = 0
    count_matrix = count_matrix.sort_index(ascending=False)
    count_matrix = count_matrix[sorted(count_matrix.columns)]

    logger.info(f"Risk heatmap: {heatmap.shape[0]}x{heatmap.shape[1]} grid")

    return {
        "loss_matrix": heatmap,
        "count_matrix": count_matrix,
        "impact_labels": ["Very High", "High", "Medium", "Low", "Very Low"],
        "likelihood_labels": ["Rare", "Unlikely", "Possible", "Likely", "Almost Certain"],
    }


def analyze_trends(df, freq="QE"):
    """Analyze risk trends over time.

    Args:
        df: Risk events DataFrame with event_date column.
        freq: Frequency for aggregation ('ME' for monthly, 'QE' for quarterly).

    Returns:
        Dict with trend DataFrames.
    """
    temp = df.copy()
    temp["event_date"] = pd.to_datetime(temp["event_date"])
    temp = temp.set_index("event_date").sort_index()

    # Event count trend
    event_trend = temp.resample(freq).size().reset_index(name="event_count")
    event_trend.columns = ["period", "event_count"]

    # Loss trend
    loss_trend = temp.resample(freq)["actual_loss"].sum().reset_index()
    loss_trend.columns = ["period", "total_loss"]

    # Group by period and severity
    temp_reset = temp.reset_index()
    temp_reset["period"] = pd.to_datetime(temp_reset["event_date"]).dt.to_period("Q")
    severity_over_time = temp_reset.groupby(["period", "severity"]).size().unstack(fill_value=0)

    # Category trend
    category_over_time = temp_reset.groupby(["period", "risk_category"]).size().unstack(fill_value=0)

    logger.info(f"Trend analysis: {len(event_trend)} periods")

    return {
        "event_trend": event_trend,
        "loss_trend": loss_trend,
        "severity_over_time": severity_over_time,
        "category_over_time": category_over_time,
    }


def aggregate_by_category(df):
    """Aggregate risk metrics by risk category.

    Args:
        df: Risk events DataFrame.

    Returns:
        DataFrame with per-category aggregates.
    """
    agg = df.groupby("risk_category").agg(
        event_count=("event_id", "count"),
        total_actual_loss=("actual_loss", "sum"),
        avg_actual_loss=("actual_loss", "mean"),
        total_potential_loss=("potential_loss", "sum"),
        avg_risk_score=("risk_score", "mean"),
        avg_composite_score=("composite_score", "mean") if "composite_score" in df.columns else ("risk_score", "mean"),
        pct_high_critical=("severity", lambda x: ((x == "High") | (x == "Critical")).mean()),
        pct_open=("status", lambda x: (x == "Open").mean()),
    ).round(2)

    agg = agg.sort_values("total_actual_loss", ascending=False)
    logger.info(f"Category aggregation:\n{agg.to_string()}")
    return agg


def aggregate_by_department(df):
    """Aggregate risk metrics by department.

    Args:
        df: Risk events DataFrame.

    Returns:
        DataFrame with per-department aggregates.
    """
    agg = df.groupby("department").agg(
        event_count=("event_id", "count"),
        total_actual_loss=("actual_loss", "sum"),
        avg_actual_loss=("actual_loss", "mean"),
        total_potential_loss=("potential_loss", "sum"),
        avg_risk_score=("risk_score", "mean"),
        pct_high_critical=("severity", lambda x: ((x == "High") | (x == "Critical")).mean()),
        pct_mitigated=("has_mitigation_plan", "mean"),
        avg_control_effectiveness=("control_effectiveness", "mean"),
    ).round(2)

    agg = agg.sort_values("total_actual_loss", ascending=False)
    logger.info(f"Department aggregation:\n{agg.to_string()}")
    return agg


def compute_risk_summary(df):
    """Compute executive summary metrics.

    Args:
        df: Risk events DataFrame (with composite scores if available).

    Returns:
        Dict with summary metrics.
    """
    summary = {
        "total_events": len(df),
        "total_actual_loss": float(df["actual_loss"].sum()),
        "total_potential_loss": float(df["potential_loss"].sum()),
        "avg_risk_score": float(df["risk_score"].mean()),
        "severity_distribution": df["severity"].value_counts().to_dict(),
        "category_distribution": df["risk_category"].value_counts().to_dict(),
        "open_risks": int((df["status"] == "Open").sum()),
        "mitigated_pct": float(df["has_mitigation_plan"].mean()),
        "top_risk_category": df.groupby("risk_category")["actual_loss"].sum().idxmax(),
        "top_risk_department": df.groupby("department")["actual_loss"].sum().idxmax(),
    }

    if "composite_score" in df.columns:
        summary["avg_composite_score"] = float(df["composite_score"].mean())

    logger.info(f"Risk Summary: {summary['total_events']} events, "
                f"${summary['total_actual_loss']:,.0f} total losses")

    return summary
