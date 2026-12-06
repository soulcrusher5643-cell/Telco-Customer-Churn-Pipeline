"""Domain feature engineering for Telecom Customer Churn modeling."""

from __future__ import annotations

import logging

import pandas as pd

from config.settings import ADDON_SERVICE_COLUMNS

logger = logging.getLogger("telco_churn.features")


def add_business_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific telecom retention features without target leakage.

    Added columns:
        - ``tenure_bucket``: Lifecycle cohort (``0-12m``, ``13-24m``, ``25-48m``, ``49m+``).
        - ``avg_billed_monthly``: ``TotalCharges / tenure.clip(lower=1)`` to safely
          capture realized monthly spend even for ``tenure == 0`` customers.
        - ``addon_count``: Count of active ``"Yes"`` add-on services across security,
          backup, protection, tech support, and streaming services.

    Args:
        df: Preprocessed feature DataFrame.

    Returns:
        Copy of ``df`` augmented with engineered business features.
    """
    required = {"tenure", "TotalCharges"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns for feature engineering: {missing}")

    featured = df.copy()

    featured["tenure_bucket"] = pd.cut(
        featured["tenure"],
        bins=[-1, 12, 24, 48, float("inf")],
        labels=["0-12m", "13-24m", "25-48m", "49m+"],
    ).astype(str)

    safe_tenure = featured["tenure"].clip(lower=1)
    featured["avg_billed_monthly"] = (featured["TotalCharges"] / safe_tenure).round(2)

    present_addons = [col for col in ADDON_SERVICE_COLUMNS if col in featured.columns]
    if present_addons:
        featured["addon_count"] = (
            (featured[present_addons] == "Yes").sum(axis=1).astype("int64")
        )
    else:
        featured["addon_count"] = 0

    logger.info(
        "Engineered business features: tenure_bucket, avg_billed_monthly, addon_count (from %d addon columns)",
        len(present_addons),
    )
    return featured
