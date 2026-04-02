"""Monte Carlo simulation for loss distribution estimation."""

import numpy as np
import pandas as pd
from scipy import stats

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


class MonteCarloSimulator:
    """Monte Carlo simulation for enterprise risk loss distribution.

    Simulates total annual losses by modeling individual risk event
    frequency and severity distributions.
    """

    def __init__(self, n_simulations=10000, random_state=42):
        """Initialize the simulator.

        Args:
            n_simulations: Number of Monte Carlo iterations.
            random_state: Random seed.
        """
        self.n_simulations = n_simulations
        self.random_state = random_state
        self.results = None
        self.loss_params = None

    def fit(self, df):
        """Fit loss distributions from historical risk event data.

        Estimates frequency (Poisson) and severity (LogNormal) parameters
        for each risk category.

        Args:
            df: Historical risk events DataFrame with actual_loss and risk_category.

        Returns:
            self
        """
        logger.info("Fitting loss distributions from historical data...")

        self.loss_params = {}

        for category in df["risk_category"].unique():
            cat_data = df[df["risk_category"] == category]
            losses = cat_data["actual_loss"].values
            losses = losses[losses > 0]

            if len(losses) < 5:
                continue

            # Frequency: average events per year
            n_years = df["year"].nunique() if "year" in df.columns else 1
            avg_frequency = len(cat_data) / max(n_years, 1)

            # Severity: fit lognormal
            log_losses = np.log(losses)
            mu = log_losses.mean()
            sigma = log_losses.std()

            self.loss_params[category] = {
                "frequency_lambda": avg_frequency,
                "severity_mu": mu,
                "severity_sigma": max(sigma, 0.1),  # floor sigma
                "n_historical": len(losses),
            }

            logger.info(f"  {category}: freq={avg_frequency:.1f}/yr, "
                       f"severity mu={mu:.2f}, sigma={sigma:.2f}")

        return self

    def simulate(self, n_simulations=None):
        """Run Monte Carlo simulation for annual loss distribution.

        For each simulation year:
        1. Sample number of events per category (Poisson)
        2. Sample loss severity per event (LogNormal)
        3. Sum total annual losses

        Args:
            n_simulations: Override number of simulations.

        Returns:
            Dict with simulation results.
        """
        if self.loss_params is None:
            raise ValueError("Call fit() first with historical data.")

        n = n_simulations or self.n_simulations
        np.random.seed(self.random_state)

        logger.info(f"Running {n:,} Monte Carlo simulations...")

        total_losses = np.zeros(n)
        category_losses = {cat: np.zeros(n) for cat in self.loss_params}

        for category, params in self.loss_params.items():
            # Simulate event frequency
            n_events = np.random.poisson(params["frequency_lambda"], n)

            for i in range(n):
                if n_events[i] > 0:
                    # Simulate individual loss amounts
                    losses = np.random.lognormal(
                        params["severity_mu"],
                        params["severity_sigma"],
                        n_events[i],
                    )
                    cat_loss = losses.sum()
                    category_losses[category][i] = cat_loss
                    total_losses[i] += cat_loss

        self.results = {
            "total_losses": total_losses,
            "category_losses": category_losses,
            "n_simulations": n,
        }

        logger.info(f"Simulation complete. Mean annual loss: ${total_losses.mean():,.0f}")
        return self.results

    def get_var(self, confidence_levels=None):
        """Calculate Value at Risk at specified confidence levels.

        VaR = maximum expected loss at a given confidence level.

        Args:
            confidence_levels: List of confidence levels (e.g., [0.90, 0.95, 0.99]).

        Returns:
            Dict mapping confidence level to VaR amount.
        """
        if self.results is None:
            raise ValueError("Call simulate() first.")

        if confidence_levels is None:
            confidence_levels = [0.90, 0.95, 0.99]

        total_losses = self.results["total_losses"]
        var_results = {}

        for cl in confidence_levels:
            var = float(np.percentile(total_losses, cl * 100))
            var_results[cl] = var
            logger.info(f"VaR({cl:.0%}): ${var:,.0f}")

        return var_results

    def get_expected_shortfall(self, confidence_levels=None):
        """Calculate Expected Shortfall (CVaR) at specified confidence levels.

        ES = expected loss given that the loss exceeds VaR.

        Args:
            confidence_levels: List of confidence levels.

        Returns:
            Dict mapping confidence level to ES amount.
        """
        if self.results is None:
            raise ValueError("Call simulate() first.")

        if confidence_levels is None:
            confidence_levels = [0.90, 0.95, 0.99]

        total_losses = self.results["total_losses"]
        es_results = {}

        for cl in confidence_levels:
            var = np.percentile(total_losses, cl * 100)
            tail_losses = total_losses[total_losses >= var]
            es = float(tail_losses.mean()) if len(tail_losses) > 0 else var
            es_results[cl] = es
            logger.info(f"ES({cl:.0%}): ${es:,.0f}")

        return es_results

    def get_statistics(self):
        """Get summary statistics from the simulation.

        Returns:
            Dict with distribution statistics.
        """
        if self.results is None:
            raise ValueError("Call simulate() first.")

        total = self.results["total_losses"]

        stats_dict = {
            "mean": float(np.mean(total)),
            "median": float(np.median(total)),
            "std": float(np.std(total)),
            "min": float(np.min(total)),
            "max": float(np.max(total)),
            "skewness": float(stats.skew(total)),
            "kurtosis": float(stats.kurtosis(total)),
            "percentile_5": float(np.percentile(total, 5)),
            "percentile_25": float(np.percentile(total, 25)),
            "percentile_75": float(np.percentile(total, 75)),
            "percentile_95": float(np.percentile(total, 95)),
        }

        # Category breakdown
        category_means = {}
        for cat, losses in self.results["category_losses"].items():
            category_means[cat] = float(np.mean(losses))
        stats_dict["category_means"] = category_means

        return stats_dict

    def get_loss_exceedance_curve(self, n_points=100):
        """Generate loss exceedance probability curve.

        Args:
            n_points: Number of points on the curve.

        Returns:
            Tuple of (loss_values, exceedance_probabilities).
        """
        if self.results is None:
            raise ValueError("Call simulate() first.")

        total = np.sort(self.results["total_losses"])
        n = len(total)

        # Sample points across the distribution
        indices = np.linspace(0, n - 1, n_points).astype(int)
        loss_values = total[indices]
        exceedance_probs = 1 - (indices / n)

        return loss_values, exceedance_probs
