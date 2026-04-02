"""Tests for Monte Carlo simulation."""

import numpy as np
import pandas as pd
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.generate_dataset import generate_risk_events
from src.analysis.monte_carlo import MonteCarloSimulator


@pytest.fixture(scope="module")
def fitted_simulator():
    """Create and fit a Monte Carlo simulator."""
    df = generate_risk_events(n_events=200, random_state=42)
    mc = MonteCarloSimulator(n_simulations=5000, random_state=42)
    mc.fit(df)
    return mc


class TestMonteCarloFit:
    def test_fit_extracts_params(self, fitted_simulator):
        """Fit should extract distribution parameters for each category."""
        assert fitted_simulator.loss_params is not None
        assert len(fitted_simulator.loss_params) > 0
        for cat, params in fitted_simulator.loss_params.items():
            assert "frequency_lambda" in params
            assert "severity_mu" in params
            assert "severity_sigma" in params
            assert params["frequency_lambda"] > 0

    def test_fit_handles_small_data(self):
        """Should handle categories with few events."""
        df = generate_risk_events(n_events=50, random_state=99)
        mc = MonteCarloSimulator(n_simulations=100)
        mc.fit(df)
        assert mc.loss_params is not None


class TestMonteCarloSimulate:
    def test_simulate_runs(self, fitted_simulator):
        """Simulation should produce results."""
        results = fitted_simulator.simulate()
        assert "total_losses" in results
        assert len(results["total_losses"]) == 5000

    def test_losses_positive(self, fitted_simulator):
        """Simulated losses should be non-negative."""
        fitted_simulator.simulate()
        assert (fitted_simulator.results["total_losses"] >= 0).all()

    def test_category_losses_sum(self, fitted_simulator):
        """Category losses should sum to total losses (approximately)."""
        fitted_simulator.simulate()
        cat_sum = sum(
            losses for losses in fitted_simulator.results["category_losses"].values()
        )
        np.testing.assert_allclose(
            cat_sum, fitted_simulator.results["total_losses"], rtol=1e-10
        )


class TestVaRAndES:
    def test_var_ordering(self, fitted_simulator):
        """Higher confidence level should give higher VaR."""
        fitted_simulator.simulate()
        var = fitted_simulator.get_var([0.90, 0.95, 0.99])
        assert var[0.90] <= var[0.95] <= var[0.99]

    def test_es_exceeds_var(self, fitted_simulator):
        """Expected Shortfall should be >= VaR at same confidence level."""
        fitted_simulator.simulate()
        var = fitted_simulator.get_var([0.95])
        es = fitted_simulator.get_expected_shortfall([0.95])
        assert es[0.95] >= var[0.95]

    def test_statistics(self, fitted_simulator):
        """Statistics should include required keys."""
        fitted_simulator.simulate()
        stats = fitted_simulator.get_statistics()
        assert "mean" in stats
        assert "median" in stats
        assert "std" in stats
        assert "skewness" in stats
        assert "category_means" in stats
        assert stats["mean"] > 0

    def test_loss_exceedance_curve(self, fitted_simulator):
        """Exceedance curve should be monotonically decreasing."""
        fitted_simulator.simulate()
        losses, probs = fitted_simulator.get_loss_exceedance_curve(50)
        assert len(losses) == 50
        assert len(probs) == 50
        # Losses should be increasing
        assert all(losses[i] <= losses[i+1] for i in range(len(losses)-1))
        # Probabilities should be decreasing
        assert all(probs[i] >= probs[i+1] for i in range(len(probs)-1))
