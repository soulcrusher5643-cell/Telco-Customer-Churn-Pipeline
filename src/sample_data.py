"""Realistic synthetic Telco Customer Churn dataset generator.

Used strictly as a reproducible fallback when the official IBM/Kaggle
``WA_Fn-UseC_-Telco-Customer-Churn.csv`` file is not yet placed in ``data/raw/``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config.settings import ADDON_SERVICE_COLUMNS, PipelineConfig

logger = logging.getLogger("telco_churn.sample_data")


def generate_synthetic_telco_data(
    output_path: Path | str = PipelineConfig().raw_data_path,
    n_rows: int = 2000,
    random_state: int = 42,
) -> Path:
    """Generate a realistic synthetic Telco Customer Churn CSV matching the raw schema.

    Args:
        output_path: Destination CSV path.
        n_rows: Number of synthetic customer records to create.
        random_state: Seed for deterministic generation.

    Returns:
        Path to the written CSV file.
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be a positive integer.")

    rng = np.random.default_rng(random_state)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    customer_ids = [f"{1000 + i:04d}-TELCO" for i in range(n_rows)]
    gender = rng.choice(["Female", "Male"], size=n_rows, p=[0.50, 0.50])
    senior_citizen = rng.choice([0, 1], size=n_rows, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], size=n_rows, p=[0.48, 0.52])
    dependents = np.where(
        partner == "Yes",
        rng.choice(["Yes", "No"], size=n_rows, p=[0.48, 0.52]),
        rng.choice(["Yes", "No"], size=n_rows, p=[0.14, 0.86]),
    )

    # Mix of early-lifecycle and long-tenured customers, including ~0.6% tenure=0 rows.
    tenure = rng.integers(1, 73, size=n_rows)
    zero_tenure_mask = rng.random(n_rows) < 0.008
    tenure[zero_tenure_mask] = 0

    contract = np.where(
        tenure <= 12,
        rng.choice(["Month-to-month", "One year", "Two year"], size=n_rows, p=[0.78, 0.16, 0.06]),
        np.where(
            tenure <= 36,
            rng.choice(["Month-to-month", "One year", "Two year"], size=n_rows, p=[0.52, 0.30, 0.18]),
            rng.choice(["Month-to-month", "One year", "Two year"], size=n_rows, p=[0.24, 0.30, 0.46]),
        ),
    )

    phone_service = rng.choice(["Yes", "No"], size=n_rows, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n_rows, p=[0.46, 0.54]),
    )

    internet_service = np.where(
        phone_service == "No",
        "DSL",
        rng.choice(["Fiber optic", "DSL", "No"], size=n_rows, p=[0.44, 0.34, 0.22]),
    )

    addons: dict[str, np.ndarray] = {}
    for col in ADDON_SERVICE_COLUMNS:
        yes_prob = 0.40 if col in ("StreamingTV", "StreamingMovies") else 0.33
        addons[col] = np.where(
            internet_service == "No",
            "No internet service",
            rng.choice(["Yes", "No"], size=n_rows, p=[yes_prob, 1.0 - yes_prob]),
        )

    paperless_billing = np.where(
        internet_service == "No",
        rng.choice(["Yes", "No"], size=n_rows, p=[0.30, 0.70]),
        rng.choice(["Yes", "No"], size=n_rows, p=[0.66, 0.34]),
    )

    payment_method = np.where(
        tenure <= 12,
        rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            size=n_rows,
            p=[0.46, 0.26, 0.14, 0.14],
        ),
        rng.choice(
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            size=n_rows,
            p=[0.25, 0.18, 0.28, 0.29],
        ),
    )

    base_charge = np.where(
        phone_service == "Yes",
        np.where(multiple_lines == "Yes", 25.0, 20.0),
        0.0,
    )
    internet_charge = np.where(
        internet_service == "Fiber optic",
        52.0,
        np.where(internet_service == "DSL", 28.0, 0.0),
    )
    addon_charge = np.zeros(n_rows, dtype=float)
    for col in ADDON_SERVICE_COLUMNS:
        addon_charge += np.where(addons[col] == "Yes", 7.5, 0.0)

    monthly_charges = np.round(
        np.clip(base_charge + internet_charge + addon_charge + rng.normal(0.0, 3.2, n_rows), 18.25, 118.75),
        2,
    )

    # Mirror the classic blank TotalCharges string when tenure == 0.
    total_numeric = np.round(tenure * monthly_charges * rng.uniform(0.96, 1.04, n_rows), 2)
    total_charges = [
        " " if t == 0 else f"{val:.2f}" for t, val in zip(tenure, total_numeric)
    ]

    # Realistic logistic risk score driving churn labels (~26% baseline churn).
    addon_sum = sum((addons[col] == "Yes").astype(int) for col in ADDON_SERVICE_COLUMNS)
    logit = (
        -1.35
        + np.where(contract == "Month-to-month", 1.15, np.where(contract == "One year", -0.35, -1.25))
        + np.where(internet_service == "Fiber optic", 0.72, np.where(internet_service == "No", -0.75, 0.0))
        + np.where(payment_method == "Electronic check", 0.55, -0.15)
        + np.where(paperless_billing == "Yes", 0.28, 0.0)
        + 0.30 * senior_citizen
        - 0.036 * tenure
        + 0.012 * (monthly_charges - 55.0)
        - 0.14 * addon_sum
        + rng.normal(0.0, 0.35, n_rows)
    )
    churn_prob = 1.0 / (1.0 + np.exp(-logit))
    churn = np.where(rng.random(n_rows) < churn_prob, "Yes", "No")

    df = pd.DataFrame(
        {
            "customerID": customer_ids,
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": addons["OnlineSecurity"],
            "OnlineBackup": addons["OnlineBackup"],
            "DeviceProtection": addons["DeviceProtection"],
            "TechSupport": addons["TechSupport"],
            "StreamingTV": addons["StreamingTV"],
            "StreamingMovies": addons["StreamingMovies"],
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
            "Churn": churn,
        }
    )

    df.to_csv(dest, index=False)
    logger.info(
        "Generated synthetic fallback dataset (%d rows, %.1f%% churn) at %s",
        len(df),
        100.0 * (df["Churn"] == "Yes").mean(),
        dest,
    )
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a synthetic Telco Customer Churn CSV in data/raw/."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PipelineConfig().raw_data_path,
        help="Output CSV path (default: data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv)",
    )
    parser.add_argument("--rows", type=int, default=2000, help="Number of synthetic rows")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    generate_synthetic_telco_data(args.output, n_rows=args.rows, random_state=args.seed)


if __name__ == "__main__":
    main()
