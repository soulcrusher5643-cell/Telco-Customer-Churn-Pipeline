"""Unit tests for data loading, preprocessing, and business feature engineering."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from config.settings import REQUIRED_RAW_COLUMNS
from src.data_loader import DataValidationError, load_and_validate_churn_data
from src.features import add_business_features
from src.preprocessing import clean_churn_data


def _make_raw_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "customerID": " 0001-A ",
                "gender": " Female ",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 0,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "OnlineBackup": "No",
                "DeviceProtection": "Yes",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 55.5,
                "TotalCharges": "   ",
                "Churn": " No ",
            },
            {
                "customerID": "0002-B",
                "gender": "Male",
                "SeniorCitizen": 1,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 10,
                "PhoneService": "Yes",
                "MultipleLines": "Yes",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "Yes",
                "Contract": "One year",
                "PaperlessBilling": "No",
                "PaymentMethod": "Credit card (automatic)",
                "MonthlyCharges": 80.0,
                "TotalCharges": "   ",
                "Churn": "Yes",
            },
        ]
    )


def test_clean_churn_data_strips_imputes_and_maps_target() -> None:
    raw = _make_raw_frame()
    cleaned, target, customer_ids = clean_churn_data(raw)

    assert "Churn" not in cleaned.columns
    assert "customerID" not in cleaned.columns
    assert list(customer_ids) == ["0001-A", "0002-B"]
    assert list(target) == [0, 1]
    assert cleaned.loc[0, "gender"] == "Female"
    assert cleaned.loc[0, "TotalCharges"] == pytest.approx(0.0)
    assert cleaned.loc[1, "TotalCharges"] == pytest.approx(800.0)
    assert pd.api.types.is_integer_dtype(cleaned["tenure"])
    assert pd.api.types.is_float_dtype(cleaned["MonthlyCharges"])


def test_clean_churn_data_rejects_invalid_target_label() -> None:
    raw = _make_raw_frame()
    raw.loc[0, "Churn"] = "Maybe"

    with pytest.raises(ValueError, match="Unexpected values in target column"):
        clean_churn_data(raw)


def test_add_business_features_handles_zero_tenure_and_addons() -> None:
    raw = _make_raw_frame()
    cleaned, _, _ = clean_churn_data(raw)
    featured = add_business_features(cleaned)

    assert featured.loc[0, "tenure_bucket"] == "0-12m"
    assert featured.loc[0, "avg_billed_monthly"] == pytest.approx(0.0)
    assert featured.loc[0, "addon_count"] == 2
    assert featured.loc[1, "avg_billed_monthly"] == pytest.approx(80.0)
    assert featured.loc[1, "addon_count"] == 3


def test_data_loader_validation_errors(tmp_path: Path) -> None:
    missing_file = tmp_path / "missing.csv"
    with pytest.raises(DataValidationError, match="not found"):
        load_and_validate_churn_data(missing_file)

    bad_csv = tmp_path / "bad_schema.csv"
    pd.DataFrame({"customerID": ["1"], "Churn": ["No"]}).to_csv(bad_csv, index=False)
    with pytest.raises(DataValidationError, match="missing required columns"):
        load_and_validate_churn_data(bad_csv, required_columns=REQUIRED_RAW_COLUMNS)
