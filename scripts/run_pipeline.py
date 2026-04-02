#!/usr/bin/env python3
"""End-to-end risk dashboard pipeline (static reports, no Streamlit UI)."""

import sys
import os
import json
import argparse
import numpy as np
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, project_root)

from src.utils.config import Config
from src.utils.logger import setup_logger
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
from src.visualization.charts import generate_all_charts


def main(no_ui=True):
    config = Config(os.path.join(project_root, "configs", "config.yaml"))
    logger = setup_logger("pipeline", log_file=config.get_path("logging", "log_file"))

    logger.info("=" * 60)
    logger.info("ENTERPRISE RISK DASHBOARD PIPELINE")
    logger.info("=" * 60)

    # Step 1: Generate data
    logger.info("\n--- Step 1: Generate Risk Events ---")
    n_events = config.get("data", "n_risk_events", default=500)
    years = config.get("data", "years", default=3)
    start_year = config.get("data", "start_year", default=2023)
    seed = config.get("data", "random_state", default=42)

    df = generate_risk_events(n_events=n_events, start_year=start_year,
                               n_years=years, random_state=seed)

    raw_path = config.get_path("data", "raw_path")
    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)

    # Step 2: Risk scoring
    logger.info("\n--- Step 2: Compute Risk Scores ---")
    df = compute_risk_scores(df)

    processed_path = config.get_path("data", "processed_path")
    Path(processed_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(processed_path, index=False)

    # Step 3: Risk analysis
    logger.info("\n--- Step 3: Risk Analysis ---")

    # Heatmap
    heatmap_data = build_risk_heatmap(df)

    # Trends
    trends = analyze_trends(df)

    # Category aggregation
    cat_agg = aggregate_by_category(df)

    # Department aggregation
    dept_agg = aggregate_by_department(df)

    # Summary
    summary = compute_risk_summary(df)

    # Step 4: Monte Carlo simulation
    logger.info("\n--- Step 4: Monte Carlo Simulation ---")
    mc_config = config.get("monte_carlo", default={})
    n_sims = mc_config.get("n_simulations", 10000)
    confidence_levels = mc_config.get("confidence_levels", [0.90, 0.95, 0.99])

    mc = MonteCarloSimulator(n_simulations=n_sims, random_state=seed)
    mc.fit(df)
    mc.simulate()

    mc_stats = mc.get_statistics()
    var_results = mc.get_var(confidence_levels)
    es_results = mc.get_expected_shortfall(confidence_levels)

    logger.info(f"Mean Annual Loss: ${mc_stats['mean']:,.0f}")
    for cl in confidence_levels:
        logger.info(f"VaR({cl:.0%}): ${var_results[cl]:,.0f}, ES({cl:.0%}): ${es_results[cl]:,.0f}")

    # Step 5: Visualization
    logger.info("\n--- Step 5: Generate Visualizations ---")
    output_dir = config.get_path("visualization", "output_dir")
    generate_all_charts(
        df, heatmap_data, trends, dept_agg, cat_agg,
        mc_losses=mc.results["total_losses"],
        var_results=var_results,
        output_dir=output_dir,
    )

    # Step 6: Save reports
    logger.info("\n--- Step 6: Save Reports ---")
    reports_path = config.get_path("evaluation", "reports_path")
    Path(reports_path).mkdir(parents=True, exist_ok=True)

    full_report = {
        "summary": summary,
        "monte_carlo": {
            "n_simulations": n_sims,
            "statistics": mc_stats,
            "var": {str(k): v for k, v in var_results.items()},
            "expected_shortfall": {str(k): v for k, v in es_results.items()},
        },
        "category_analysis": cat_agg.to_dict(),
        "department_analysis": dept_agg.to_dict(),
    }

    with open(os.path.join(reports_path, "risk_report.json"), "w") as f:
        json.dump(full_report, f, indent=2, default=str)

    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info(f"  Total Events: {summary['total_events']}")
    logger.info(f"  Total Losses: ${summary['total_actual_loss']:,.0f}")
    logger.info(f"  VaR(95%): ${var_results[0.95]:,.0f}")
    logger.info(f"  Top Risk Category: {summary['top_risk_category']}")
    logger.info("=" * 60)

    if not no_ui:
        logger.info("\nTo launch the Streamlit dashboard:")
        logger.info("  streamlit run app.py")

    return full_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Risk Dashboard Pipeline")
    parser.add_argument("--no-ui", action="store_true", default=True,
                       help="Skip launching Streamlit UI (default: True)")
    args = parser.parse_args()
    main(no_ui=args.no_ui)
