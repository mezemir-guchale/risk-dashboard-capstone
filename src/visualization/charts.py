"""Plotly and matplotlib charts for the Risk Dashboard."""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

from src.utils.logger import setup_logger

logger = setup_logger(__name__)

# Use plotly if available with kaleido for static export, otherwise matplotlib
try:
    import plotly.graph_objects as go
    import plotly.express as px
    from plotly.subplots import make_subplots
    import kaleido
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    logger.info("Plotly/Kaleido not available, using matplotlib fallback.")


def plot_risk_heatmap(heatmap_data, output_path=None):
    """Create risk heatmap (likelihood x impact).

    Args:
        heatmap_data: Output from build_risk_heatmap().
        output_path: Path to save figure.
    """
    count_matrix = heatmap_data["count_matrix"]

    if PLOTLY_AVAILABLE:
        fig = go.Figure(data=go.Heatmap(
            z=count_matrix.values,
            x=heatmap_data["likelihood_labels"],
            y=heatmap_data["impact_labels"],
            colorscale="RdYlGn_r",
            text=count_matrix.values.astype(int),
            texttemplate="%{text}",
            textfont={"size": 14},
        ))
        fig.update_layout(
            title="Risk Heatmap: Event Count by Likelihood x Impact",
            xaxis_title="Likelihood",
            yaxis_title="Impact",
            width=700,
            height=500,
        )
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            fig.write_image(output_path)
    else:
        fig, ax = plt.subplots(figsize=(10, 7))
        im = ax.imshow(count_matrix.values, cmap="RdYlGn_r", aspect="auto")
        ax.set_xticks(range(len(heatmap_data["likelihood_labels"])))
        ax.set_xticklabels(heatmap_data["likelihood_labels"])
        ax.set_yticks(range(len(heatmap_data["impact_labels"])))
        ax.set_yticklabels(heatmap_data["impact_labels"])
        ax.set_xlabel("Likelihood")
        ax.set_ylabel("Impact")
        ax.set_title("Risk Heatmap: Event Count by Likelihood x Impact")

        for i in range(count_matrix.shape[0]):
            for j in range(count_matrix.shape[1]):
                ax.text(j, i, int(count_matrix.values[i, j]),
                       ha="center", va="center", fontsize=12, fontweight="bold")

        plt.colorbar(im, ax=ax, label="Event Count")
        plt.tight_layout()
        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)

    logger.info(f"Risk heatmap saved to {output_path}")


def plot_loss_distribution(total_losses, var_results=None, output_path=None):
    """Plot Monte Carlo loss distribution histogram.

    Args:
        total_losses: Array of simulated total losses.
        var_results: Dict of VaR values at different confidence levels.
        output_path: Path to save figure.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    ax.hist(total_losses, bins=80, density=True, alpha=0.7, color="steelblue", edgecolor="white")

    if var_results:
        colors = {"0.9": "#f39c12", "0.95": "#e74c3c", "0.99": "#8e44ad"}
        for cl, var in var_results.items():
            color = colors.get(str(cl), "red")
            ax.axvline(x=var, color=color, linestyle="--", linewidth=2,
                      label=f"VaR({cl:.0%}) = ${var:,.0f}")

    ax.set_xlabel("Annual Loss ($)")
    ax.set_ylabel("Density")
    ax.set_title("Monte Carlo Loss Distribution")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    # Format x-axis with commas
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Loss distribution plot saved to {output_path}")
    plt.close(fig)


def plot_trend_lines(trends, output_path=None):
    """Plot risk event trends over time.

    Args:
        trends: Output from analyze_trends().
        output_path: Path to save figure.
    """
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))

    # Event count trend
    event_trend = trends["event_trend"]
    axes[0].plot(event_trend["period"], event_trend["event_count"],
                marker="o", color="#2c3e50", linewidth=2)
    axes[0].fill_between(event_trend["period"], event_trend["event_count"], alpha=0.1, color="#2c3e50")
    axes[0].set_ylabel("Number of Risk Events")
    axes[0].set_title("Risk Events Over Time")
    axes[0].grid(True, alpha=0.3)

    # Loss trend
    loss_trend = trends["loss_trend"]
    axes[1].bar(loss_trend["period"], loss_trend["total_loss"], color="#e74c3c", alpha=0.7)
    axes[1].set_ylabel("Total Losses ($)")
    axes[1].set_title("Quarterly Loss Trend")
    axes[1].grid(True, alpha=0.3)
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Trend plots saved to {output_path}")
    plt.close(fig)


def plot_department_comparison(dept_agg, output_path=None):
    """Bar chart comparing departments by total loss and event count.

    Args:
        dept_agg: Output from aggregate_by_department().
        output_path: Path to save figure.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    departments = dept_agg.index.tolist()
    x = np.arange(len(departments))
    width = 0.5

    # Total loss
    colors = plt.cm.Reds(np.linspace(0.3, 0.8, len(departments)))
    ax1.barh(x, dept_agg["total_actual_loss"], color=colors, edgecolor="gray")
    ax1.set_yticks(x)
    ax1.set_yticklabels(departments)
    ax1.set_xlabel("Total Actual Loss ($)")
    ax1.set_title("Total Loss by Department")
    ax1.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f"${x:,.0f}"))
    ax1.grid(True, alpha=0.3, axis="x")

    # Risk profile
    ax2.barh(x - 0.2, dept_agg["pct_high_critical"] * 100, height=0.35,
            color="#e74c3c", alpha=0.8, label="% High/Critical")
    ax2.barh(x + 0.2, dept_agg["pct_mitigated"] * 100, height=0.35,
            color="#27ae60", alpha=0.8, label="% Mitigated")
    ax2.set_yticks(x)
    ax2.set_yticklabels(departments)
    ax2.set_xlabel("Percentage (%)")
    ax2.set_title("Risk Profile by Department")
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis="x")

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Department comparison saved to {output_path}")
    plt.close(fig)


def plot_category_breakdown(cat_agg, output_path=None):
    """Pie and bar chart for risk category breakdown.

    Args:
        cat_agg: Output from aggregate_by_category().
        output_path: Path to save figure.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    categories = cat_agg.index.tolist()
    losses = cat_agg["total_actual_loss"].values
    counts = cat_agg["event_count"].values

    colors = plt.cm.Set2(np.linspace(0, 1, len(categories)))

    # Pie chart of loss distribution
    ax1.pie(losses, labels=categories, autopct="%1.1f%%", colors=colors, startangle=90)
    ax1.set_title("Loss Distribution by Risk Category")

    # Bar chart of event counts
    ax2.bar(categories, counts, color=colors, edgecolor="gray")
    ax2.set_ylabel("Number of Events")
    ax2.set_title("Event Count by Risk Category")
    ax2.tick_params(axis="x", rotation=45)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        logger.info(f"Category breakdown saved to {output_path}")
    plt.close(fig)


def generate_all_charts(df, heatmap_data, trends, dept_agg, cat_agg,
                        mc_losses=None, var_results=None, output_dir=None):
    """Generate all static charts for the risk dashboard.

    Args:
        df: Risk events DataFrame.
        heatmap_data: Risk heatmap data.
        trends: Trend analysis results.
        dept_agg: Department aggregation.
        cat_agg: Category aggregation.
        mc_losses: Monte Carlo total losses array.
        var_results: VaR results dict.
        output_dir: Output directory.
    """
    if output_dir is None:
        output_dir = "reports/figures"
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    plot_risk_heatmap(heatmap_data, f"{output_dir}/risk_heatmap.png")
    plot_trend_lines(trends, f"{output_dir}/risk_trends.png")
    plot_department_comparison(dept_agg, f"{output_dir}/department_comparison.png")
    plot_category_breakdown(cat_agg, f"{output_dir}/category_breakdown.png")

    if mc_losses is not None:
        plot_loss_distribution(mc_losses, var_results, f"{output_dir}/loss_distribution.png")

    logger.info(f"All charts generated in {output_dir}")
