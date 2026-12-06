"""Preprocessing pipelines, stratified model training, and model comparison."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config.settings import PipelineConfig

logger = logging.getLogger("telco_churn.modeling")


@dataclass(frozen=True)
class ModelComparisonResult:
    """Container holding trained candidate pipelines, metrics, and out-of-sample split."""

    best_model_name: str
    best_pipeline: Pipeline
    metrics: dict[str, dict[str, Any]]
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    test_probabilities: np.ndarray


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
) -> ColumnTransformer:
    """Construct a leakage-safe ColumnTransformer for numeric and categorical features.

    Numeric features receive median imputation and standard scaling.
    Categorical features receive most-frequent imputation and dense one-hot encoding
    (``sparse_output=False``) so both linear and tree-boosting estimators work uniformly.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_features)),
            ("cat", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
    )


def _evaluate_predictions(
    y_true: pd.Series,
    y_prob: np.ndarray,
    y_pred: np.ndarray,
    cv_scores: np.ndarray,
) -> dict[str, Any]:
    """Compute classification and ranking metrics on the held-out test split."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "cv_roc_auc_mean": float(np.mean(cv_scores)),
        "cv_roc_auc_std": float(np.std(cv_scores)),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def train_and_compare_models(
    features: pd.DataFrame,
    target: pd.Series,
    config: PipelineConfig = PipelineConfig(),
) -> ModelComparisonResult:
    """Train and compare LogisticRegression vs HistGradientBoostingClassifier.

    Performs a stratified train/test split before fitting any transformers to avoid
    data leakage, computes 5-fold stratified CV ROC-AUC on the training split,
    evaluates held-out test metrics, and selects the champion model by test ROC-AUC.
    """
    if len(features) != len(target):
        raise ValueError("features and target must have identical row counts.")

    numeric_features = features.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = features.select_dtypes(exclude=["number"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=target,
    )

    logger.info(
        "Stratified split complete: train=%d (churn %.2f%%), test=%d (churn %.2f%%)",
        len(X_train),
        100.0 * float(y_train.mean()),
        len(X_test),
        100.0 * float(y_test.mean()),
    )

    candidates = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=config.random_state,
        ),
        "HistGradientBoostingClassifier": HistGradientBoostingClassifier(
            random_state=config.random_state,
        ),
    }

    min_class_count = int(y_train.value_counts().min())
    n_splits = max(2, min(5, min_class_count))
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=config.random_state,
    )

    metrics: dict[str, dict[str, Any]] = {}
    fitted_pipelines: dict[str, Pipeline] = {}
    test_probabilities_map: dict[str, np.ndarray] = {}

    for model_name, estimator in candidates.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(numeric_features, categorical_features)),
                ("classifier", estimator),
            ]
        )

        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
        )

        pipeline.fit(X_train, y_train)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        model_metrics = _evaluate_predictions(y_test, y_prob, y_pred, cv_scores)
        metrics[model_name] = model_metrics
        fitted_pipelines[model_name] = pipeline
        test_probabilities_map[model_name] = y_prob

        logger.info(
            "Model %-30s | ROC-AUC=%.4f | PR-AUC=%.4f | F1=%.4f | Recall=%.4f | CV ROC-AUC=%.4f±%.4f",
            model_name,
            model_metrics["roc_auc"],
            model_metrics["pr_auc"],
            model_metrics["f1"],
            model_metrics["recall"],
            model_metrics["cv_roc_auc_mean"],
            model_metrics["cv_roc_auc_std"],
        )

    best_model_name = max(metrics, key=lambda name: metrics[name]["roc_auc"])
    logger.info(
        "Selected best model by test ROC-AUC: %s (ROC-AUC=%.4f)",
        best_model_name,
        metrics[best_model_name]["roc_auc"],
    )

    return ModelComparisonResult(
        best_model_name=best_model_name,
        best_pipeline=fitted_pipelines[best_model_name],
        metrics=metrics,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        test_probabilities=test_probabilities_map[best_model_name],
    )


def save_model_artifacts(
    result: ModelComparisonResult,
    model_path: Path | str,
    metrics_path: Path | str,
) -> tuple[Path, Path]:
    """Persist the trained champion pipeline and comparison metrics to disk."""
    model_dest = Path(model_path)
    metrics_dest = Path(metrics_path)
    model_dest.parent.mkdir(parents=True, exist_ok=True)
    metrics_dest.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(result.best_pipeline, model_dest)
    payload = {
        "best_model_name": result.best_model_name,
        "metrics": result.metrics,
    }
    metrics_dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("Saved champion model artifact to %s and metrics to %s", model_dest, metrics_dest)
    return model_dest, metrics_dest


def load_model_artifacts(
    model_path: Path | str,
    metrics_path: Path | str,
) -> tuple[Pipeline, str, dict[str, dict[str, Any]]]:
    """Load a previously persisted champion pipeline and comparison metrics."""
    pipeline: Pipeline = joblib.load(Path(model_path))
    meta = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    return pipeline, str(meta["best_model_name"]), dict(meta["metrics"])


def explain_single_prediction(
    pipeline: Pipeline,
    featured_row: pd.DataFrame,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Return top per-feature contributions for a single scored customer row.

    For linear classifiers (such as ``LogisticRegression``), computes exact
    log-odds contributions ``coef * transformed_value`` across active features.
    For non-linear classifiers, returns an empty list cleanly.
    """
    preprocessor = pipeline.named_steps.get("preprocessor")
    classifier = pipeline.named_steps.get("classifier")
    if preprocessor is None or classifier is None or not hasattr(classifier, "coef_"):
        return []

    transformed = preprocessor.transform(featured_row)
    feature_names = preprocessor.get_feature_names_out()
    coefs = classifier.coef_[0]
    contributions = transformed[0] * coefs

    drivers: list[dict[str, Any]] = []
    for raw_name, val, contrib in zip(feature_names, transformed[0], contributions):
        # Skip inactive one-hot dummy columns so explanations focus on present attributes.
        if raw_name.startswith("cat__") and abs(float(val)) < 1e-9:
            continue
        if abs(float(contrib)) < 1e-4:
            continue
        clean_name = raw_name.split("__", 1)[-1].replace("_", " ")
        drivers.append(
            {
                "feature": clean_name,
                "contribution": round(float(contrib), 4),
                "direction": "Increases churn risk" if contrib > 0 else "Reduces churn risk",
            }
        )

    drivers.sort(key=lambda d: abs(d["contribution"]), reverse=True)
    return drivers[:top_k]
