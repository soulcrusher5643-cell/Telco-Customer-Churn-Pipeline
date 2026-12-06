"""Business retention offer targeting and revenue-at-risk prioritization."""

from __future__ import annotations

import logging
from typing import Sequence

import numpy as np
import pandas as pd

from config.settings import PipelineConfig

logger = logging.getLogger("telco_churn.decision")

ACTION_PRIORITY_OUTREACH = "Priority Account Outreach + Custom Retention Offer"
ACTION_TARGETED_DISCOUNT = "Targeted Retention Discount / Plan Check"
ACTION_PROACTIVE_ENGAGEMENT = "Proactive Engagement / Auto-Pay & Bundle Nudge"
ACTION_STANDARD_MONITORING = "Standard Monitoring"


def _classify_risk_tier(prob: float, config: PipelineConfig) -> str:
    if prob >= config.high_risk_threshold:
        return "High"
    if prob >= config.medium_risk_threshold:
        return "Medium"
    return "Low"


def _classify_action(prob: float, monthly_charge: float, config: PipelineConfig) -> str:
    if prob >= config.high_risk_threshold:
        if monthly_charge >= config.high_value_monthly_charge:
            return ACTION_PRIORITY_OUTREACH
        return ACTION_TARGETED_DISCOUNT
    if prob >= config.medium_risk_threshold:
        return ACTION_PROACTIVE_ENGAGEMENT
    return ACTION_STANDARD_MONITORING


def assign_retention_actions(
    customers_df: pd.DataFrame,
    churn_probabilities: Sequence[float] | pd.Series | np.ndarray,
    config: PipelineConfig = PipelineConfig(),
    customer_ids: Sequence[str] | pd.Series | None = None,
) -> pd.DataFrame:
    """Score customer retention priority, monthly revenue at risk, and action tier.

    Args:
        customers_df: Customer feature DataFrame containing at least ``MonthlyCharges``
            (and ``customerID`` unless ``customer_ids`` is supplied explicitly).
        churn_probabilities: Predicted churn probabilities in ``[0.0, 1.0]``.
        config: Pipeline configuration containing risk and value thresholds.
        customer_ids: Optional aligned customer identifiers.

    Returns:
        DataFrame containing customer identifiers, key context columns,
        ``churn_probability``, ``monthly_revenue_at_risk``, ``risk_tier``,
        ``value_tier``, and ``retention_action``, sorted descending by
        ``churn_probability``.

    Raises:
        ValueError: On row-length mismatches, missing required columns, or
            probabilities outside ``[0.0, 1.0]``.
    """
    if "MonthlyCharges" not in customers_df.columns:
        raise ValueError("customers_df must contain 'MonthlyCharges'.")

    probs = np.asarray(churn_probabilities, dtype="float64")
    if len(probs) != len(customers_df):
        raise ValueError(
            f"Length mismatch: {len(customers_df)} customer rows vs {len(probs)} probabilities."
        )
    if np.isnan(probs).any() or np.any((probs < 0.0) | (probs > 1.0)):
        raise ValueError("All churn_probabilities must be finite values in [0.0, 1.0].")

    result = pd.DataFrame(index=customers_df.index)

    if customer_ids is not None:
        if len(customer_ids) != len(customers_df):
            raise ValueError("customer_ids length must match customers_df length.")
        result[config.id_col] = pd.Series(customer_ids, index=customers_df.index).astype(str)
    elif config.id_col in customers_df.columns:
        result[config.id_col] = customers_df[config.id_col].astype(str)
    else:
        raise ValueError(
            f"Either customers_df must contain '{config.id_col}' or customer_ids must be provided."
        )

    context_columns = (
        "tenure",
        "tenure_bucket",
        "Contract",
        "InternetService",
        "PaymentMethod",
        "addon_count",
        "MonthlyCharges",
        "TotalCharges",
    )
    for col in context_columns:
        if col in customers_df.columns:
            result[col] = customers_df[col]

    monthly_charges = customers_df["MonthlyCharges"].astype("float64").to_numpy()
    result["churn_probability"] = np.round(probs, 6)
    result["monthly_revenue_at_risk"] = np.round(probs * monthly_charges, 2)
    result["risk_tier"] = [_classify_risk_tier(float(p), config) for p in probs]
    result["value_tier"] = np.where(
        monthly_charges >= config.high_value_monthly_charge,
        "High Value",
        "Standard Value",
    )
    result["retention_action"] = [
        _classify_action(float(p), float(m), config)
        for p, m in zip(probs, monthly_charges)
    ]

    prioritized = result.sort_values(
        by=["churn_probability", "monthly_revenue_at_risk"],
        ascending=[False, False],
    ).reset_index(drop=True)

    logger.info(
        "Assigned retention actions for %d customers | Total monthly revenue at risk: $%.2f",
        len(prioritized),
        float(prioritized["monthly_revenue_at_risk"].sum()),
    )
    return prioritized
