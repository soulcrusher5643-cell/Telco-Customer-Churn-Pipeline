# Telecom Customer Churn Retention & Offer Targeting

A modular, reproducible Python Data Science & Machine Learning capstone project framed as a **Telecom Customer Churn Retention & Offer Targeting** business decision system.

---

## Problem Statement

Subscription telecom operators lose recurring monthly revenue whenever active subscribers churn—particularly early-tenure, month-to-month, and fiber-optic subscribers. Treating all customers identically with blanket discounts erodes margin, while failing to prioritize high-value at-risk accounts leaves preventable recurring revenue unprotected.

## Objective

Build an end-to-end, leakage-free machine learning and business decision pipeline that:
1. Cleans and validates raw subscriber billing and service records (`WA_Fn-UseC_-Telco-Customer-Churn.csv`).
2. Engineers interpretable domain features representing tenure cohorts, realized monthly spend, and service stickiness.
3. Benchmarks linear and gradient-boosted classifiers on a stratified split and selects the champion model by held-out ROC-AUC.
4. Translates predicted churn probabilities and `MonthlyCharges` into tiered retention actions and `monthly_revenue_at_risk`.
5. Produces auditable CSV/text deliverables and a self-contained executive HTML dashboard (`outputs/business_report.html`).

## Proposed Solution

The solution separates **data ingestion**, **preprocessing**, **domain feature engineering**, **leakage-safe modeling**, **commercial retention decisioning**, and **executive HTML reporting** into typed, logged Python modules configured via an immutable dataclass ([`PipelineConfig`](file:///C:/Users/Trimil%20Triliver%20John/Downloads/SEP/Mentoring%20Project/config/settings.py)).

Customers are segmented into four actionable retention tiers using configurable probability thresholds (`high_risk_threshold = 0.60`, `medium_risk_threshold = 0.35`) and revenue thresholds (`high_value_monthly_charge = 70.0`):

| Churn Probability | Monthly Charges | Retention Action |
| :--- | :--- | :--- |
| `>= 0.60` (High Risk) | `>= $70.00` (High Value) | **Priority Account Outreach + Custom Retention Offer** |
| `>= 0.60` (High Risk) | `< $70.00` (Standard Value) | **Targeted Retention Discount / Plan Check** |
| `0.35` to `< 0.60` (Medium Risk) | Any | **Proactive Engagement / Auto-Pay & Bundle Nudge** |
| `< 0.35` (Low Risk) | Any | **Standard Monitoring** |

## Project Architecture

```text
Mentoring Project/
├── config/
│   ├── __init__.py
│   └── settings.py            # Frozen PipelineConfig dataclass and schema constants
├── data/
│   ├── raw/                   # Place WA_Fn-UseC_-Telco-Customer-Churn.csv here
│   └── processed/             # Cleaned & feature-enriched dataset output
├── logs/                      # Pipeline execution logs (ignored by git)
├── outputs/
│   ├── retention_targets.csv  # Prioritized customer list sorted by churn_probability
│   ├── evaluation_summary.txt # Model comparison & retention tier summary
│   └── business_report.html   # Self-contained dark slate/blue HTML dashboard
├── src/
│   ├── __init__.py
│   ├── logging_utils.py       # Console + file logger configuration
│   ├── sample_data.py         # Synthetic Telco Churn CSV fallback generator
│   ├── data_loader.py         # Schema & non-empty CSV validation
│   ├── preprocessing.py       # Whitespace stripping, TotalCharges imputation, target mapping
│   ├── features.py            # tenure_bucket, avg_billed_monthly, addon_count
│   ├── modeling.py            # ColumnTransformer + LogisticRegression vs HistGradientBoostingClassifier
│   ├── decision.py            # Retention offer tiering & monthly_revenue_at_risk
│   ├── report_html.py         # Searchable/filterable HTML executive dashboard
│   ├── inference.py           # Single-record & CSV batch scoring helpers
│   ├── web_app.py             # Interactive FastAPI web app for live user input
│   └── pipeline.py            # End-to-end orchestration CLI
├── tests/
│   ├── __init__.py
│   ├── test_preprocessing.py  # Preprocessing, feature engineering & validation tests
│   └── test_decision.py       # Retention tiering, boundary & sorting tests
├── pytest.ini
├── requirements.txt
├── research_notes.md
└── README.md
```

## Data Source

This project targets the **IBM / Kaggle Telco Customer Churn** dataset (`WA_Fn-UseC_-Telco-Customer-Churn.csv`, 21 columns including `customerID`, demographics, service subscriptions, contract/billing attributes, `MonthlyCharges`, `TotalCharges`, and `Churn`).

### Using the Real Dataset vs. Out-of-the-Box Fallback
- **Drop in the real dataset:** Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` and place it at `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`. The pipeline will automatically detect and validate it.
- **Automatic synthetic fallback:** If `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` is absent when running `python -m src.pipeline`, [`generate_synthetic_telco_data`](file:///C:/Users/Trimil%20Triliver%20John/Downloads/SEP/Mentoring%20Project/src/sample_data.py) generates a realistic 2,000-row synthetic CSV matching the exact 21-column schema (including blank `" "` `TotalCharges` on `tenure == 0` accounts) so the pipeline runs cleanly out of the box. Pass `--no-synthetic-fallback` to disable automatic generation.

## Technologies Used

- **Python 3.13** (`dataclasses`, `pathlib`, `logging`, `argparse`)
- **pandas** (`3.0.5`) & **numpy** (`2.5.1`) for tabular data processing
- **scikit-learn** (`1.9.0`) for `ColumnTransformer`, `Pipeline`, `StratifiedKFold`, `LogisticRegression`, `HistGradientBoostingClassifier`, and evaluation metrics
- **pytest** (`9.2.0`) for automated unit testing
- **HTML5 / CSS3 / Vanilla JS** for the self-contained executive dashboard (`outputs/business_report.html`)

## Setup Instructions

```powershell
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install pinned dependencies
pip install -r requirements.txt
```

## How to Run the Project

```powershell
# Run the complete pipeline (uses data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv,
# or generates synthetic fallback data if the CSV is not present)
python -m src.pipeline

# Optional: generate synthetic sample data standalone
python -m src.sample_data --rows 2000 --seed 42

# Optional: enforce strict failure if real CSV is missing
python -m src.pipeline --no-synthetic-fallback

# Launch the interactive web app for live single-customer input & CSV upload
python -m src.web_app
```

Then open `http://127.0.0.1:8000` in your browser to enter custom customer attributes or upload a CSV file and calculate churn risk and retention actions interactively.

Generated outputs:
- `data/processed/cleaned_churn_data.csv`
- `outputs/retention_targets.csv`
- `outputs/evaluation_summary.txt`
- `outputs/business_report.html` (open directly in any browser)
- `logs/pipeline.log`

## How to Run Tests

```powershell
python -m pytest -v
```

## Results

Running `python -m src.pipeline` on the 2,000-row synthetic fallback cohort (`1,600` train / `400` held-out stratified test, `18.50%` test churn rate):

| Model | Test ROC-AUC | PR-AUC | F1 | Precision | Recall | Accuracy | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** *(Champion)* | **0.8408** | **0.5789** | **0.5534** | 0.4318 | **0.7703** | 0.7700 | **0.8513 ± 0.0280** |
| **HistGradientBoostingClassifier** | 0.8179 | 0.4925 | 0.4065 | **0.5102** | 0.3378 | **0.8175** | 0.8117 ± 0.0277 |

Out-of-sample retention targeting summary (`400` evaluated customers):
- **Total Monthly Revenue at Risk:** `$10,780.95` (`$129,371.40` annualized run-rate)
- **Priority Account Outreach + Custom Retention Offer:** `87` customers (`80.6%` avg churn prob, `$6,270.00/mo` at risk — `58.2%` of total at-risk monthly revenue)
- **Targeted Retention Discount / Plan Check:** `31` customers (`71.4%` avg churn prob, `$1,200.53/mo` at risk)
- **Proactive Engagement / Auto-Pay & Bundle Nudge:** `39` customers (`45.4%` avg churn prob, `$1,289.88/mo` at risk)
- **Standard Monitoring:** `243` customers (`12.8%` avg churn prob, `$2,020.54/mo` at risk)

*(Note: Replace `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv` with the official 7,043-row IBM/Kaggle CSV and re-run `python -m src.pipeline` to refresh all metrics and reports on the real dataset.)*

## Limitations

- **Default Synthetic Fallback:** Out-of-the-box execution used the generated 2,000-row synthetic dataset because the official Kaggle CSV was not present in `data/raw/`.
- **Single-Snapshot Features:** The Telco schema captures a static account snapshot without longitudinal usage logs, support ticket sentiment, or competitor price changes.
- **Unadjusted Offer Uplift:** `monthly_revenue_at_risk` assumes current `MonthlyCharges` equals short-term retention value without modeling customer-level offer acceptance elasticity or gross margin.
- **Un-calibrated Thresholds:** Classification and tier thresholds (`0.60`, `0.35`, `$70.00`) are static policy defaults; `class_weight="balanced"` shifts predicted probabilities upward relative to the empirical base rate.

## Future Improvements

1. Apply **probability calibration** (`CalibratedClassifierCV` with isotonic or sigmoid scaling) when using `class_weight="balanced"` so `churn_probability * MonthlyCharges` is unbiased in expected dollar terms.
2. Add **hyperparameter tuning** (`RandomizedSearchCV` / `GridSearchCV`) and SHAP feature explanations per high-risk customer in `business_report.html`.
3. Incorporate **uplift / causal retention modeling** to distinguish persuadable customers from lost causes or sure things.
4. Persist trained model artifacts (`joblib`) with versioned schema checks for batch/API scoring.
