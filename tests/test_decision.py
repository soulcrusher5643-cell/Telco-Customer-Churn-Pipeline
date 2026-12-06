"""Unit tests for business retention tiering and revenue-at-risk scoring."""

from __future__ import annotations

import pandas as pd
import pytest

from config.settings import PipelineConfig
from src.decision import (
    ACTION_PRIORITY_OUTREACH,
    ACTION_PROACTIVE_ENGAGEMENT,
    ACTION_STANDARD_MONITORING,
    ACTION_TARGETED_DISCOUNT,
    assign_retention_actions,
)


def test_assign_retention_actions_tiers_and_sorting() -> None:
    config = PipelineConfig()
    customers = pd.DataFrame(
        {
            "customerID": ["C-LOW", "C-MED", "C-HIGH-STD", "C-HIGH-HV"],
            "MonthlyCharges": [90.0, 50.0, 50.0, 85.0],
            "tenure": [40, 18, 4, 3],
        }
    )
    probs = [0.20, 0.45, 0.70, 0.85]

    ranked = assign_retention_actions(customers, probs, config=config)

    # Sorted descending by churn_probability
    assert list(ranked["customerID"]) == ["C-HIGH-HV", "C-HIGH-STD", "C-MED", "C-LOW"]
    assert list(ranked["retention_action"]) == [
        ACTION_PRIORITY_OUTREACH,
        ACTION_TARGETED_DISCOUNT,
        ACTION_PROACTIVE_ENGAGEMENT,
        ACTION_STANDARD_MONITORING,
    ]
    assert list(ranked["risk_tier"]) == ["High", "High", "Medium", "Low"]
    assert ranked.loc[0, "monthly_revenue_at_risk"] == pytest.approx(72.25)
    assert ranked.loc[1, "monthly_revenue_at_risk"] == pytest.approx(35.0)
    assert ranked.loc[2, "monthly_revenue_at_risk"] == pytest.approx(22.5)
    assert ranked.loc[3, "monthly_revenue_at_risk"] == pytest.approx(18.0)


def test_assign_retention_actions_threshold_boundaries() -> None:
    config = PipelineConfig(
        high_risk_threshold=0.60,
        medium_risk_threshold=0.35,
        high_value_monthly_charge=70.0,
    )
    customers = pd.DataFrame(
        {
            "customerID": ["B1", "B2", "B3"],
            "MonthlyCharges": [70.0, 69.99, 100.0],
        }
    )
    ranked = assign_retention_actions(customers, [0.60, 0.60, 0.35], config=config)

    by_id = ranked.set_index("customerID")
    assert by_id.loc["B1", "retention_action"] == ACTION_PRIORITY_OUTREACH
    assert by_id.loc["B2", "retention_action"] == ACTION_TARGETED_DISCOUNT
    assert by_id.loc["B3", "retention_action"] == ACTION_PROACTIVE_ENGAGEMENT


def test_assign_retention_actions_rejects_invalid_probabilities() -> None:
    customers = pd.DataFrame({"customerID": ["C1"], "MonthlyCharges": [60.0]})

    with pytest.raises(ValueError, match="\\[0.0, 1.0\\]"):
        assign_retention_actions(customers, [1.25])

    with pytest.raises(ValueError, match="Length mismatch"):
        assign_retention_actions(customers, [0.2, 0.3])
