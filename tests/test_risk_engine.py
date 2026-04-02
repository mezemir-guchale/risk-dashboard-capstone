"""Tests for the risk analysis engine."""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.generate_dataset import generate_risk_events
from src.analysis.risk_engine import (
    compute_risk_scores,
    build_risk_heatmap,
    analyze_trends,
    aggregate_by_category,
    aggregate_by_department,
    compute_risk_summary,
    SEVERITY_WEIGHTS,
)


@pytest.fixture(scope="module")
def risk_data():
    """Generate sample risk events."""
    df = generate_risk_events(n_events=200, random_state=42)
    return df


class TestRiskScores:
    def test_composite_score_added(self, risk_data):
        """Should add composite_score column."""
        result = compute_risk_scores(risk_data)
        assert "composite_score" in result.columns
        assert "normalized_score" in result.columns

    def test_normalized_score_range(self, risk_data):
        """Normalized score should be in [0, 100]."""
        result = compute_risk_scores(risk_data)
        assert result["normalized_score"].min() >= 0
        assert result["normalized_score"].max() <= 100

    def test_severity_weight_mapping(self, risk_data):
        """Severity weights should be correctly mapped."""
        result = compute_risk_scores(risk_data)
        for sev, weight in SEVERITY_WEIGHTS.items():
            mask = result["severity"] == sev
            if mask.any():
                assert (result.loc[mask, "severity_weight"] == weight).all()


class TestRiskHeatmap:
    def test_heatmap_structure(self, risk_data):
        """Heatmap should return required keys."""
        result = build_risk_heatmap(risk_data)
        assert "loss_matrix" in result
        assert "count_matrix" in result
        assert "impact_labels" in result
        assert "likelihood_labels" in result

    def test_heatmap_dimensions(self, risk_data):
        """Heatmap matrix should be 5x5."""
        result = build_risk_heatmap(risk_data)
        assert result["count_matrix"].shape == (5, 5)

    def test_counts_non_negative(self, risk_data):
        """All heatmap counts should be non-negative."""
        result = build_risk_heatmap(risk_data)
        assert (result["count_matrix"].values >= 0).all()


class TestTrends:
    def test_trend_output(self, risk_data):
        """Trend analysis should return expected keys."""
        result = analyze_trends(risk_data)
        assert "event_trend" in result
        assert "loss_trend" in result
        assert "severity_over_time" in result
        assert "category_over_time" in result

    def test_event_trend_positive(self, risk_data):
        """Event counts should be positive."""
        result = analyze_trends(risk_data)
        assert (result["event_trend"]["event_count"] > 0).all()


class TestAggregations:
    def test_category_aggregation(self, risk_data):
        """Category aggregation should cover all categories."""
        df = compute_risk_scores(risk_data)
        result = aggregate_by_category(df)
        assert len(result) > 0
        assert "event_count" in result.columns
        assert "total_actual_loss" in result.columns

    def test_department_aggregation(self, risk_data):
        """Department aggregation should cover all departments."""
        result = aggregate_by_department(risk_data)
        assert len(result) > 0
        assert "event_count" in result.columns
        assert result["event_count"].sum() == len(risk_data)


class TestSummary:
    def test_summary_keys(self, risk_data):
        """Summary should contain all required keys."""
        df = compute_risk_scores(risk_data)
        result = compute_risk_summary(df)
        assert "total_events" in result
        assert "total_actual_loss" in result
        assert "open_risks" in result
        assert "severity_distribution" in result
        assert result["total_events"] == len(risk_data)
