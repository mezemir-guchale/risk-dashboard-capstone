"""Data loading utilities for Risk Dashboard project."""

import pandas as pd
from pathlib import Path

from src.utils.config import Config
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def load_risk_events(path=None):
    """Load risk event data from CSV.

    Args:
        path: Optional path override.

    Returns:
        pd.DataFrame with risk events.
    """
    if path is None:
        config = Config()
        path = config.get_path("data", "raw_path")

    if not Path(path).exists():
        raise FileNotFoundError(f"Risk data not found: {path}")

    df = pd.read_csv(path)
    df["event_date"] = pd.to_datetime(df["event_date"])
    logger.info(f"Loaded {len(df)} risk events from {path}")
    return df
