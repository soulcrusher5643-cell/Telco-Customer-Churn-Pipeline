"""Tests for inference preprocessing, single-customer prediction, and FastAPI routes."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from config.settings import PipelineConfig
from src.pipeline import run_pipeline
from src.preprocessing import clean_inference_data
from src.web_app import create_app


def _sample_customer_payload() -> dict[str, object]:
    return {
        "customerID": "CUST-TEST-01",
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 0,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 92.5,
        "TotalCharges": "   ",
    }


def test_clean_inference_data_without_churn_column() -> None:
    raw = pd.DataFrame([_sample_customer_payload()])
    cleaned, ids = clean_inference_data(raw)

    assert "customerID" not in cleaned.columns
    assert "Churn" not in cleaned.columns
    assert list(ids) == ["CUST-TEST-01"]
    assert cleaned.loc[0, "TotalCharges"] == pytest.approx(0.0)


def test_web_app_single_and_batch_prediction(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        raw_data_path=tmp_path / "raw.csv",
        processed_data_path=tmp_path / "processed.csv",
        retention_targets_path=tmp_path / "targets.csv",
        evaluation_summary_path=tmp_path / "summary.txt",
        html_report_path=tmp_path / "report.html",
        model_artifact_path=tmp_path / "champion_model.joblib",
        metrics_artifact_path=tmp_path / "model_metrics.json",
        log_file_path=tmp_path / "pipeline.log",
    )
    run_pipeline(config=cfg, allow_synthetic_fallback=True, synthetic_rows=200)

    app = create_app(config=cfg)
    client = TestClient(app)

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert "Telco Retention Decision Suite" in home_resp.text
    assert "Account Risk Assessment Input" in home_resp.text

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"

    pred_resp = client.post("/api/predict", json=_sample_customer_payload())
    assert pred_resp.status_code == 200
    body = pred_resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_tier"] in {"High", "Medium", "Low"}
    assert body["value_tier"] == "High Value"
    assert body["engineered_features"]["tenure_bucket"] == "0-12m"
    assert body["engineered_features"]["addon_count"] == 2
    assert body["monthly_revenue_at_risk"] == pytest.approx(
        round(body["churn_probability"] * 92.5, 2)
    )

    csv_bytes = pd.DataFrame([_sample_customer_payload()]).to_csv(index=False).encode("utf-8")
    batch_resp = client.post(
        "/api/predict-csv",
        files={"file": ("customers.csv", csv_bytes, "text/csv")},
    )
    assert batch_resp.status_code == 200
    batch_json = batch_resp.json()
    assert batch_json["total_customers"] == 1
    assert len(batch_json["preview_rows"]) == 1
