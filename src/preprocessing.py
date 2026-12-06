"""Data cleaning and normalization for the Telco Customer Churn dataset."""

from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger("telco_churn.preprocessing")


def _normalize_feature_frame(
    df: pd.DataFrame,
    id_col: str = "customerID",
) -> tuple[pd.DataFrame, pd.Series]:
    """Normalize string whitespace, numeric fields, and TotalCharges without target handling."""
    required = {id_col, "tenure", "MonthlyCharges", "TotalCharges"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns for preprocessing: {missing}")

    working = df.copy().reset_index(drop=True)

    # Strip whitespace on all string/object columns without mutating nulls.
    string_cols = working.select_dtypes(include=["object", "string"]).columns
    for col in string_cols:
        working[col] = working[col].apply(
            lambda val: val.strip() if isinstance(val, str) else val
        )

    # Normalize tenure and MonthlyCharges as clean non-negative numeric columns.
    working["tenure"] = pd.to_numeric(working["tenure"], errors="coerce")
    if working["tenure"].isna().any():
        tenure_median = float(working["tenure"].median(skipna=True) or 0.0)
        working["tenure"] = working["tenure"].fillna(tenure_median)
    working["tenure"] = working["tenure"].clip(lower=0).round().astype("int64")

    working["MonthlyCharges"] = pd.to_numeric(working["MonthlyCharges"], errors="coerce")
    if working["MonthlyCharges"].isna().any():
        monthly_median = float(working["MonthlyCharges"].median(skipna=True) or 0.0)
        working["MonthlyCharges"] = working["MonthlyCharges"].fillna(monthly_median)
    working["MonthlyCharges"] = working["MonthlyCharges"].clip(lower=0.0).astype("float64")

    if "SeniorCitizen" in working.columns:
        working["SeniorCitizen"] = (
            pd.to_numeric(working["SeniorCitizen"], errors="coerce")
            .fillna(0)
            .clip(lower=0, upper=1)
            .astype("int64")
        )

    # Convert TotalCharges to numeric and impute zero-tenure / missing values.
    working["TotalCharges"] = pd.to_numeric(working["TotalCharges"], errors="coerce")
    missing_total_mask = working["TotalCharges"].isna()
    n_missing_total = int(missing_total_mask.sum())
    if n_missing_total > 0:
        zero_tenure_mask = missing_total_mask & (working["tenure"] == 0)
        positive_tenure_mask = missing_total_mask & (working["tenure"] > 0)
        working.loc[zero_tenure_mask, "TotalCharges"] = 0.0
        working.loc[positive_tenure_mask, "TotalCharges"] = (
            working.loc[positive_tenure_mask, "tenure"]
            * working.loc[positive_tenure_mask, "MonthlyCharges"]
        )
        logger.info(
            "Imputed %d missing TotalCharges entries (%d zero-tenure -> 0.0, %d positive-tenure -> tenure*MonthlyCharges)",
            n_missing_total,
            int(zero_tenure_mask.sum()),
            int(positive_tenure_mask.sum()),
        )
    working["TotalCharges"] = working["TotalCharges"].clip(lower=0.0).astype("float64")

    customer_ids = working[id_col].astype("string").str.strip()
    customer_ids.name = id_col

    return working, customer_ids


def clean_inference_data(
    df: pd.DataFrame,
    id_col: str = "customerID",
    target_col: str = "Churn",
) -> tuple[pd.DataFrame, pd.Series]:
    """Clean raw Telco customer records for inference (with or without ``Churn``).

    Args:
        df: Input DataFrame containing customer feature columns.
        id_col: Name of the customer identifier column.
        target_col: Optional target column name to drop if present.

    Returns:
        Tuple of ``(cleaned_features, customer_ids)``.
    """
    working, customer_ids = _normalize_feature_frame(df, id_col=id_col)
    drop_cols = [col for col in (id_col, target_col) if col in working.columns]
    cleaned = working.drop(columns=drop_cols)
    return cleaned, customer_ids


def clean_churn_data(
    df: pd.DataFrame,
    target_col: str = "Churn",
    id_col: str = "customerID",
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Clean raw Telco churn data and separate features, binary target, and IDs.

    Args:
        df: Raw validated input DataFrame.
        target_col: Name of the binary churn target column.
        id_col: Name of the customer identifier column.

    Returns:
        Tuple of ``(cleaned, target, customer_ids)``.

    Raises:
        ValueError: If required columns are missing or ``target_col`` contains
            unmapped/null values.
    """
    if target_col not in df.columns:
        raise ValueError(f"Missing required columns for preprocessing: ['{target_col}']")

    working, customer_ids = _normalize_feature_frame(df, id_col=id_col)

    target_raw = working[target_col]
    target_mapped = target_raw.map({"Yes": 1, "No": 0})
    if target_mapped.isna().any():
        bad_values = sorted({str(v) for v in target_raw[target_mapped.isna()].unique()})
        raise ValueError(
            f"Unexpected values in target column '{target_col}': {bad_values}. "
            "Expected only 'Yes' or 'No'."
        )
    target = target_mapped.astype("int64")
    target.name = target_col

    cleaned = working.drop(columns=[target_col, id_col])

    logger.info(
        "Preprocessing complete: %d rows, %d features, churn rate %.2f%%",
        len(cleaned),
        cleaned.shape[1],
        100.0 * float(target.mean()),
    )
    return cleaned, target, customer_ids
