"""Data loading and schema validation for the Telco Customer Churn dataset."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Sequence

import pandas as pd

from config.settings import REQUIRED_RAW_COLUMNS

logger = logging.getLogger("telco_churn.data_loader")


class DataValidationError(Exception):
    """Raised when the input dataset is missing, empty, or violates required schema."""


def load_and_validate_churn_data(
    csv_path: Path | str,
    required_columns: Sequence[str] = REQUIRED_RAW_COLUMNS,
) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV and validate its presence and schema.

    Args:
        csv_path: Path to the CSV file.
        required_columns: Column names required for downstream processing.

    Returns:
        Validated raw ``pd.DataFrame``.

    Raises:
        DataValidationError: If the file does not exist, cannot be parsed, is empty,
            or lacks any required column.
    """
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        raise DataValidationError(
            f"Input dataset not found at '{path}'. Place WA_Fn-UseC_-Telco-Customer-Churn.csv "
            "in data/raw/ or run the pipeline with synthetic fallback enabled."
        )

    try:
        df = pd.read_csv(path, dtype={"customerID": "string"})
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError(f"Input dataset at '{path}' is empty.") from exc
    except Exception as exc:  # pragma: no cover - defensive IO error conversion
        raise DataValidationError(f"Failed to read CSV at '{path}': {exc}") from exc

    if df.empty:
        raise DataValidationError(f"Input dataset at '{path}' contains 0 rows.")

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise DataValidationError(
            f"Input dataset at '{path}' is missing required columns: {missing_columns}"
        )

    logger.info(
        "Loaded and validated dataset from %s (%d rows, %d columns)",
        path,
        len(df),
        len(df.columns),
    )
    return df
