"""Centralized configuration for the Telco Customer Churn Retention pipeline."""

from dataclasses import dataclass
from pathlib import Path


REQUIRED_FEATURE_COLUMNS: tuple[str, ...] = (
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
)

REQUIRED_RAW_COLUMNS: tuple[str, ...] = REQUIRED_FEATURE_COLUMNS + ("Churn",)

ADDON_SERVICE_COLUMNS: tuple[str, ...] = (
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable configuration controlling paths, modeling, and retention rules."""

    raw_data_path: Path = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    processed_data_path: Path = Path("data/processed/cleaned_churn_data.csv")
    retention_targets_path: Path = Path("outputs/retention_targets.csv")
    evaluation_summary_path: Path = Path("outputs/evaluation_summary.txt")
    html_report_path: Path = Path("outputs/business_report.html")
    model_artifact_path: Path = Path("outputs/champion_model.joblib")
    metrics_artifact_path: Path = Path("outputs/model_metrics.json")
    log_file_path: Path = Path("logs/pipeline.log")

    target_col: str = "Churn"
    id_col: str = "customerID"
    test_size: float = 0.2
    random_state: int = 42

    high_risk_threshold: float = 0.60
    medium_risk_threshold: float = 0.35
    high_value_monthly_charge: float = 70.0
    report_top_n_customers: int = 150
