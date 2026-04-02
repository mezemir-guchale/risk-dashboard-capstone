"""Generate comprehensive enterprise risk event dataset."""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def generate_risk_events(n_events=500, start_year=2023, n_years=3, random_state=42):
    """Generate enterprise risk events across multiple categories and departments.

    Creates a realistic dataset for a fictional financial services company
    with operational, financial, compliance, market, credit, and technology risks.

    Args:
        n_events: Number of risk events to generate.
        start_year: Starting year for the dataset.
        n_years: Number of years of data.
        random_state: Random seed.

    Returns:
        pd.DataFrame with risk event records.
    """
    np.random.seed(random_state)
    logger.info(f"Generating {n_events} enterprise risk events over {n_years} years...")

    departments = ["Finance", "Operations", "IT", "Compliance", "Trading", "HR"]
    risk_categories = ["Operational", "Financial", "Compliance", "Market", "Credit", "Technology"]
    severity_levels = ["Low", "Medium", "High", "Critical"]

    # Risk sub-types by category
    risk_subtypes = {
        "Operational": ["Process Failure", "Human Error", "System Outage", "Fraud", "Vendor Issue"],
        "Financial": ["Revenue Miss", "Budget Overrun", "Liquidity Issue", "FX Loss", "Investment Loss"],
        "Compliance": ["Regulatory Breach", "Policy Violation", "Audit Finding", "License Expiry", "Data Privacy"],
        "Market": ["Interest Rate", "Equity Risk", "Commodity Risk", "Volatility Spike", "Correlation Break"],
        "Credit": ["Default Event", "Downgrade", "Concentration Risk", "Settlement Failure", "Counterparty Risk"],
        "Technology": ["Cyber Attack", "Data Breach", "System Failure", "Integration Issue", "Legacy Risk"],
    }

    # Status options
    statuses = ["Open", "In Progress", "Mitigated", "Closed", "Accepted"]

    # Generate dates across the period
    start_date = datetime(start_year, 1, 1)
    end_date = datetime(start_year + n_years, 1, 1)
    date_range_days = (end_date - start_date).days

    # Generate events
    records = []
    for i in range(n_events):
        category = np.random.choice(risk_categories, p=[0.25, 0.20, 0.15, 0.15, 0.15, 0.10])
        department = np.random.choice(departments, p=[0.20, 0.25, 0.15, 0.15, 0.15, 0.10])

        # Severity distribution varies by category
        if category in ["Market", "Credit"]:
            sev_probs = [0.15, 0.30, 0.35, 0.20]
        elif category == "Compliance":
            sev_probs = [0.20, 0.35, 0.30, 0.15]
        else:
            sev_probs = [0.30, 0.35, 0.25, 0.10]

        severity = np.random.choice(severity_levels, p=sev_probs)

        # Loss amount depends on severity
        severity_multipliers = {"Low": 1, "Medium": 5, "High": 20, "Critical": 100}
        base_loss = np.random.lognormal(8, 1.5)
        actual_loss = base_loss * severity_multipliers[severity] * np.random.uniform(0.5, 1.5)
        potential_loss = actual_loss * np.random.uniform(1.5, 5.0)

        # Event date
        event_date = start_date + timedelta(days=int(np.random.uniform(0, date_range_days)))

        # Resolution time depends on severity
        resolution_days = {
            "Low": np.random.exponential(15),
            "Medium": np.random.exponential(30),
            "High": np.random.exponential(60),
            "Critical": np.random.exponential(90),
        }[severity]

        # Status based on time and severity
        days_since = (end_date - event_date).days
        if days_since > resolution_days * 2:
            status = np.random.choice(["Closed", "Mitigated"], p=[0.7, 0.3])
        elif days_since > resolution_days:
            status = np.random.choice(["Mitigated", "In Progress", "Closed"], p=[0.4, 0.3, 0.3])
        else:
            status = np.random.choice(["Open", "In Progress", "Accepted"], p=[0.5, 0.3, 0.2])

        # Likelihood score (1-5)
        likelihood = np.random.choice([1, 2, 3, 4, 5], p=[0.15, 0.25, 0.30, 0.20, 0.10])

        # Impact score (1-5)
        impact_map = {"Low": [0.5, 0.3, 0.1, 0.05, 0.05],
                      "Medium": [0.1, 0.3, 0.35, 0.15, 0.1],
                      "High": [0.05, 0.1, 0.25, 0.35, 0.25],
                      "Critical": [0.02, 0.05, 0.13, 0.30, 0.50]}
        impact = np.random.choice([1, 2, 3, 4, 5], p=impact_map[severity])

        subtype = np.random.choice(risk_subtypes[category])

        # Risk owner
        owners = [f"Manager_{dept[:3]}_{j}" for dept in departments for j in range(3)]
        owner = np.random.choice(owners)

        # Mitigation plan flag
        has_mitigation = np.random.choice([0, 1], p=[0.3, 0.7])

        # Control effectiveness (1-5, where 5 is most effective)
        control_effectiveness = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.15, 0.30, 0.30, 0.15])

        records.append({
            "event_id": f"RE-{i+1:04d}",
            "event_date": event_date.strftime("%Y-%m-%d"),
            "department": department,
            "risk_category": category,
            "risk_subtype": subtype,
            "severity": severity,
            "likelihood": int(likelihood),
            "impact": int(impact),
            "risk_score": int(likelihood * impact),
            "actual_loss": round(actual_loss, 2),
            "potential_loss": round(potential_loss, 2),
            "status": status,
            "resolution_days": round(resolution_days, 1),
            "risk_owner": owner,
            "has_mitigation_plan": int(has_mitigation),
            "control_effectiveness": int(control_effectiveness),
            "quarter": f"Q{(event_date.month - 1) // 3 + 1} {event_date.year}",
            "year": event_date.year,
            "month": event_date.month,
        })

    df = pd.DataFrame(records)
    logger.info(f"Generated {len(df)} risk events")
    logger.info(f"Category distribution:\n{df['risk_category'].value_counts().to_string()}")
    logger.info(f"Severity distribution:\n{df['severity'].value_counts().to_string()}")
    logger.info(f"Total actual losses: ${df['actual_loss'].sum():,.0f}")

    return df


def main():
    from src.utils.config import Config
    config = Config()
    n = config.get("data", "n_risk_events", default=500)
    years = config.get("data", "years", default=3)
    start = config.get("data", "start_year", default=2023)
    seed = config.get("data", "random_state", default=42)

    df = generate_risk_events(n_events=n, start_year=start, n_years=years, random_state=seed)

    raw_path = config.get_path("data", "raw_path")
    Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)
    logger.info(f"Saved {len(df)} risk events to {raw_path}")

    return df


if __name__ == "__main__":
    main()
