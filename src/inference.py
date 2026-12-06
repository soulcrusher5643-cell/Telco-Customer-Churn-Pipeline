"""Inference helpers for scoring single customer inputs and batch CSV uploads."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from config.settings import REQUIRED_FEATURE_COLUMNS, PipelineConfig
from src.decision import assign_retention_actions
from src.features import add_business_features
from src.modeling import explain_single_prediction, load_model_artifacts
from src.pipeline import run_pipeline
from src.preprocessing import clean_inference_data

logger = logging.getLogger("telco_churn.inference")


def ensure_trained_bundle(
    config: PipelineConfig = PipelineConfig(),
) -> tuple[Pipeline, str, dict[str, dict[str, Any]]]:
    """Load persisted model artifacts, or run the training pipeline if absent."""
    model_path = Path(config.model_artifact_path)
    metrics_path = Path(config.metrics_artifact_path)
    if model_path.exists() and metrics_path.exists():
        return load_model_artifacts(model_path, metrics_path)

    logger.info("Trained model artifacts not found; running pipeline to train and persist artifacts.")
    run_pipeline(config=config)
    return load_model_artifacts(model_path, metrics_path)


def score_dataframe(
    raw_df: pd.DataFrame,
    pipeline: Pipeline,
    config: PipelineConfig = PipelineConfig(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate, clean, engineer features, predict churn, and assign retention actions.

    Args:
        raw_df: Input DataFrame containing at least ``REQUIRED_FEATURE_COLUMNS``.
        pipeline: Fitted scikit-learn preprocessing + classifier pipeline.
        config: Pipeline configuration containing thresholds.

    Returns:
        Tuple of ``(prioritized_targets_df, featured_df)``.

    Raises:
        ValueError: If the DataFrame is empty or missing required feature columns.
    """
    if raw_df.empty:
        raise ValueError("Uploaded dataset contains 0 rows.")

    missing = [col for col in REQUIRED_FEATURE_COLUMNS if col not in raw_df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {missing}")

    cleaned, customer_ids = clean_inference_data(
        raw_df,
        id_col=config.id_col,
        target_col=config.target_col,
    )
    featured = add_business_features(cleaned)
    probs = pipeline.predict_proba(featured)[:, 1]
    prioritized = assign_retention_actions(
        customers_df=featured,
        churn_probabilities=probs,
        config=config,
        customer_ids=customer_ids,
    )
    return prioritized, featured


def predict_single_customer(
    customer_payload: dict[str, Any],
    pipeline: Pipeline,
    config: PipelineConfig = PipelineConfig(),
) -> dict[str, Any]:
    """Score a single customer dictionary and return structured prediction & drivers."""
    raw_df = pd.DataFrame([customer_payload])
    prioritized, featured = score_dataframe(raw_df, pipeline=pipeline, config=config)

    row = prioritized.iloc[0]
    feat_row = featured.iloc[[0]]
    drivers = explain_single_prediction(pipeline, feat_row, top_k=5)

    churn_prob = float(row["churn_probability"])
    monthly_risk = float(row["monthly_revenue_at_risk"])
    return {
        "customerID": str(row[config.id_col]),
        "churn_probability": churn_prob,
        "churn_probability_pct": round(churn_prob * 100.0, 2),
        "predicted_churn": "Yes" if churn_prob >= 0.5 else "No",
        "risk_tier": str(row["risk_tier"]),
        "value_tier": str(row["value_tier"]),
        "retention_action": str(row["retention_action"]),
        "monthly_charges": float(row["MonthlyCharges"]),
        "total_charges": float(row["TotalCharges"]),
        "monthly_revenue_at_risk": monthly_risk,
        "annualized_revenue_at_risk": round(monthly_risk * 12.0, 2),
        "engineered_features": {
            "tenure_bucket": str(feat_row["tenure_bucket"].iloc[0]),
            "avg_billed_monthly": float(feat_row["avg_billed_monthly"].iloc[0]),
            "addon_count": int(feat_row["addon_count"].iloc[0]),
        },
        "top_drivers": drivers,
    }
