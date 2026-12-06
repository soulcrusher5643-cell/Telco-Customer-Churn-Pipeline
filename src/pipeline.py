"""End-to-end orchestration pipeline for Telecom Customer Churn Retention."""

from __future__ import annotations

import argparse
from pathlib import Path

from config.settings import PipelineConfig
from src.data_loader import load_and_validate_churn_data
from src.decision import assign_retention_actions
from src.features import add_business_features
from src.logging_utils import configure_logging
from src.modeling import (
    ModelComparisonResult,
    save_model_artifacts,
    train_and_compare_models,
)
from src.preprocessing import clean_churn_data
from src.report_html import generate_business_report
from src.sample_data import generate_synthetic_telco_data


def _write_evaluation_summary(
    summary_path: Path,
    model_result: ModelComparisonResult,
    retention_targets_df,
    config: PipelineConfig,
    dataset_source_note: str,
) -> Path:
    """Persist a plain-text evaluation & retention action summary."""
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "TELCO CUSTOMER CHURN RETENTION & OFFER TARGETING - EVALUATION SUMMARY",
        "=" * 72,
        f"Data Source           : {dataset_source_note}",
        f"Train / Test Split    : {len(model_result.X_train)} train / {len(model_result.X_test)} test (stratified, test_size={config.test_size})",
        f"Selected Best Model   : {model_result.best_model_name} (criterion: test ROC-AUC)",
        "",
        "MODEL COMPARISON (HELD-OUT TEST SET)",
        "-" * 72,
    ]
    for name, m in model_result.metrics.items():
        cm = m["confusion_matrix"]
        lines.extend(
            [
                f"Model: {name}",
                f"  ROC-AUC        : {m['roc_auc']:.4f}",
                f"  PR-AUC         : {m['pr_auc']:.4f}",
                f"  F1-Score       : {m['f1']:.4f}",
                f"  Precision      : {m['precision']:.4f}",
                f"  Recall         : {m['recall']:.4f}",
                f"  Accuracy       : {m['accuracy']:.4f}",
                f"  CV ROC-AUC     : {m['cv_roc_auc_mean']:.4f} +/- {m['cv_roc_auc_std']:.4f}",
                f"  Confusion Mat  : TP={cm['tp']}, FP={cm['fp']}, FN={cm['fn']}, TN={cm['tn']}",
                "",
            ]
        )

    total_rev_risk = float(retention_targets_df["monthly_revenue_at_risk"].sum())
    lines.extend(
        [
            "RETENTION TARGETING SUMMARY",
            "-" * 72,
            f"Evaluated Customers        : {len(retention_targets_df)}",
            f"Total Monthly Rev at Risk  : ${total_rev_risk:,.2f}",
            f"Annualized Rev at Risk     : ${total_rev_risk * 12.0:,.2f}",
            "",
            "Counts & Revenue at Risk by Retention Action:",
        ]
    )

    grouped = (
        retention_targets_df.groupby("retention_action", sort=False)
        .agg(
            customers=("retention_action", "size"),
            avg_prob=("churn_probability", "mean"),
            rev_at_risk=("monthly_revenue_at_risk", "sum"),
        )
        .reset_index()
    )
    for _, row in grouped.iterrows():
        lines.append(
            f"  - {row['retention_action']}: {int(row['customers'])} customers | "
            f"avg prob={100.0 * float(row['avg_prob']):.1f}% | "
            f"monthly rev at risk=${float(row['rev_at_risk']):,.2f}"
        )

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary_path


def run_pipeline(
    config: PipelineConfig = PipelineConfig(),
    allow_synthetic_fallback: bool = True,
    synthetic_rows: int = 2000,
) -> dict[str, object]:
    """Execute the full Telco Customer Churn Retention pipeline end to end."""
    logger = configure_logging(log_file=config.log_file_path)
    logger.info("Starting Telco Customer Churn Retention pipeline")

    raw_path = Path(config.raw_data_path)
    dataset_source_note = f"Provided dataset ({raw_path})"
    if not raw_path.exists():
        if not allow_synthetic_fallback:
            raise FileNotFoundError(
                f"Dataset not found at '{raw_path}' and synthetic fallback is disabled."
            )
        logger.warning(
            "Dataset not found at %s; generating synthetic fallback dataset (%d rows). "
            "Replace this file with the real WA_Fn-UseC_-Telco-Customer-Churn.csv for production analysis.",
            raw_path,
            synthetic_rows,
        )
        generate_synthetic_telco_data(
            output_path=raw_path,
            n_rows=synthetic_rows,
            random_state=config.random_state,
        )
        dataset_source_note = f"Synthetic fallback CSV ({raw_path}, {synthetic_rows} rows)"

    raw_df = load_and_validate_churn_data(raw_path)
    cleaned_df, target, customer_ids = clean_churn_data(
        raw_df,
        target_col=config.target_col,
        id_col=config.id_col,
    )
    featured_df = add_business_features(cleaned_df)

    # Save cleaned & feature-enriched dataset for auditability.
    processed_path = Path(config.processed_data_path)
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    processed_export = featured_df.copy()
    processed_export.insert(0, config.id_col, customer_ids)
    processed_export[config.target_col] = target
    processed_export.to_csv(processed_path, index=False)
    logger.info("Saved processed dataset to %s", processed_path)

    model_result = train_and_compare_models(featured_df, target, config=config)

    # Score strictly out-of-sample held-out customers.
    test_customer_ids = customer_ids.loc[model_result.X_test.index]
    retention_targets_df = assign_retention_actions(
        customers_df=model_result.X_test,
        churn_probabilities=model_result.test_probabilities,
        config=config,
        customer_ids=test_customer_ids,
    )

    targets_path = Path(config.retention_targets_path)
    targets_path.parent.mkdir(parents=True, exist_ok=True)
    retention_targets_df.to_csv(targets_path, index=False)
    logger.info("Saved prioritized retention targets to %s", targets_path)

    summary_path = _write_evaluation_summary(
        summary_path=Path(config.evaluation_summary_path),
        model_result=model_result,
        retention_targets_df=retention_targets_df,
        config=config,
        dataset_source_note=dataset_source_note,
    )
    logger.info("Saved evaluation summary to %s", summary_path)

    report_path = generate_business_report(
        retention_targets=retention_targets_df,
        model_metrics=model_result.metrics,
        best_model_name=model_result.best_model_name,
        output_path=config.html_report_path,
        config=config,
        dataset_source_note=dataset_source_note,
    )

    model_path, metrics_path = save_model_artifacts(
        result=model_result,
        model_path=config.model_artifact_path,
        metrics_path=config.metrics_artifact_path,
    )

    logger.info("Pipeline finished successfully")
    return {
        "best_model_name": model_result.best_model_name,
        "metrics": model_result.metrics,
        "retention_targets_path": targets_path,
        "evaluation_summary_path": summary_path,
        "html_report_path": report_path,
        "processed_data_path": processed_path,
        "model_artifact_path": model_path,
        "metrics_artifact_path": metrics_path,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Telco Customer Churn Retention & Offer Targeting pipeline."
    )
    parser.add_argument(
        "--raw-path",
        type=Path,
        default=PipelineConfig().raw_data_path,
        help="Path to WA_Fn-UseC_-Telco-Customer-Churn.csv",
    )
    parser.add_argument(
        "--no-synthetic-fallback",
        action="store_true",
        help="Fail instead of generating synthetic fallback data if raw CSV is absent.",
    )
    parser.add_argument(
        "--synthetic-rows",
        type=int,
        default=2000,
        help="Number of rows to generate when synthetic fallback is triggered.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    cfg = PipelineConfig(raw_data_path=args.raw_path)
    run_pipeline(
        config=cfg,
        allow_synthetic_fallback=not args.no_synthetic_fallback,
        synthetic_rows=args.synthetic_rows,
    )
