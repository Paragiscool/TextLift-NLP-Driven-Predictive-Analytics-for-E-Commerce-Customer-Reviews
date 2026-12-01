"""Structured-only baseline modeling pipeline for TextLift.

Trains XGBoost and LightGBM baselines on structured features only (Rating
deliberately excluded), using fold-internal SMOTE inside an imblearn Pipeline
wrapped with Platt scaling (CalibratedClassifierCV) to restore calibrated
probabilities. Evaluates with minority-class (0 = Not Recommended) PR-AUC,
minority recall, ROC-AUC, and Brier score.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.data_loader import (
    CATEGORICAL_FEATURES,
    NUMERIC_BASE_FEATURES,
    RETROSPECTIVE_COL,
    TARGET_COL,
    get_structured_feature_names,
)

ModelType = Literal["xgboost", "lightgbm"]


@dataclass
class CVResult:
    """Container for out-of-fold cross-validation predictions and metrics."""

    model_name: str
    oof_proba_pos: np.ndarray
    fold_metrics: pd.DataFrame
    summary_metrics: dict[str, float]


def build_structured_preprocessor(
    include_positive_feedback: bool = True,
) -> ColumnTransformer:
    """Build a ColumnTransformer for structured baseline features.

    Numeric features are standardized (required so SMOTE's Euclidean k-NN
    distance is not dominated by feature scale) and categorical taxonomy
    columns are one-hot encoded into dense arrays.

    Args:
        include_positive_feedback: If True, uses the retrospective analysis
            framing (includes positive_feedback_count). If False, uses the
            submission-time framing (excludes it).

    Returns:
        Unfitted ColumnTransformer.
    """
    num_cols = list(NUMERIC_BASE_FEATURES)
    if include_positive_feedback:
        num_cols.append(RETROSPECTIVE_COL)
    cat_cols = list(CATEGORICAL_FEATURES)

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ],
        remainder="drop",
    )


def _make_classifier(
    model_type: ModelType = "xgboost",
    random_state: int = 42,
    model_params: dict[str, Any] | None = None,
) -> XGBClassifier | LGBMClassifier:
    """Instantiate a reproducible XGBoost or LightGBM binary classifier."""
    if model_type == "xgboost":
        params: dict[str, Any] = {
            "n_estimators": 300,
            "max_depth": 4,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "eval_metric": "logloss",
            "random_state": random_state,
            "n_jobs": -1,
        }
        if model_params:
            params.update(model_params)
        return XGBClassifier(**params)

    if model_type == "lightgbm":
        params = {
            "n_estimators": 300,
            "max_depth": 5,
            "num_leaves": 31,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": random_state,
            "n_jobs": -1,
            "verbose": -1,
        }
        if model_params:
            params.update(model_params)
        return LGBMClassifier(**params)

    raise ValueError(f"Unsupported model_type: {model_type!r}. Use 'xgboost' or 'lightgbm'.")


def build_baseline_pipeline(
    model_type: ModelType = "xgboost",
    include_positive_feedback: bool = True,
    use_smote: bool = True,
    calibrate: bool = True,
    calibration_cv: int = 5,
    random_state: int = 42,
    model_params: dict[str, Any] | None = None,
) -> ImbPipeline | CalibratedClassifierCV:
    """Build the structured baseline pipeline with fold-internal SMOTE + Platt calibration.

    When `calibrate=True`, the entire `imblearn` pipeline (preprocessing -> SMOTE ->
    classifier) is wrapped in `CalibratedClassifierCV(method='sigmoid')`. This ensures
    SMOTE runs strictly inside each calibration training fold while Platt scaling is
    fit on the un-resampled held-out fold, correcting SMOTE's probability distortion.

    Args:
        model_type: 'xgboost' or 'lightgbm'.
        include_positive_feedback: Retrospective framing (True) vs. submission-time (False).
        use_smote: Whether to apply SMOTE inside the training fold.
        calibrate: Whether to wrap the pipeline in Platt scaling (sigmoid calibration).
        calibration_cv: Number of internal CV folds for Platt calibration.
        random_state: Seed for reproducibility across SMOTE, CV, and classifier.
        model_params: Optional dict overriding default classifier hyperparameters.

    Returns:
        Unfitted sklearn-compatible estimator.
    """
    steps: list[tuple[str, Any]] = [
        ("preprocessor", build_structured_preprocessor(include_positive_feedback)),
    ]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=random_state)))
    steps.append(("classifier", _make_classifier(model_type, random_state, model_params)))

    base_pipeline = ImbPipeline(steps=steps)

    if not calibrate:
        return base_pipeline

    inner_cv = StratifiedKFold(
        n_splits=calibration_cv,
        shuffle=True,
        random_state=random_state,
    )
    return CalibratedClassifierCV(
        estimator=base_pipeline,
        method="sigmoid",
        cv=inner_cv,
    )


def compute_binary_metrics(
    y_true: np.ndarray | pd.Series,
    y_proba_pos: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Compute imbalance-aware metrics centered on the minority class (0 = Not Recommended).

    Args:
        y_true: Ground-truth binary labels (0 = Not Recommended, 1 = Recommended).
        y_proba_pos: Predicted probability of class 1 (Recommended).
        threshold: Decision threshold on P(y=1); predictions < threshold are class 0.

    Returns:
        Dictionary of metrics including primary minority-class PR-AUC and recall.
    """
    y_arr = np.asarray(y_true, dtype=int)
    p_pos = np.asarray(y_proba_pos, dtype=float)
    p_neg = 1.0 - p_pos
    y_neg = (y_arr == 0).astype(int)
    y_pred = (p_pos >= threshold).astype(int)

    return {
        "pr_auc_minority": float(average_precision_score(y_neg, p_neg)),
        "roc_auc": float(roc_auc_score(y_arr, p_pos)),
        "recall_minority": float(recall_score(y_arr, y_pred, pos_label=0, zero_division=0)),
        "precision_minority": float(precision_score(y_arr, y_pred, pos_label=0, zero_division=0)),
        "f1_minority": float(f1_score(y_arr, y_pred, pos_label=0, zero_division=0)),
        "pr_auc_majority": float(average_precision_score(y_arr, p_pos)),
        "brier_score": float(brier_score_loss(y_arr, p_pos)),
    }


def cross_validate_baseline(
    train_df: pd.DataFrame,
    model_type: ModelType = "xgboost",
    include_positive_feedback: bool = True,
    use_smote: bool = True,
    calibrate: bool = True,
    n_splits: int = 5,
    calibration_cv: int = 3,
    random_state: int = 42,
    model_params: dict[str, Any] | None = None,
) -> CVResult:
    """Run stratified k-fold CV on the training split with strictly fold-internal SMOTE.

    Args:
        train_df: Training DataFrame (never pass the held-out test set here).
        model_type: 'xgboost' or 'lightgbm'.
        include_positive_feedback: Retrospective framing (True) vs. submission-time (False).
        use_smote: Apply SMOTE inside each training fold.
        calibrate: Wrap pipeline with Platt calibration.
        n_splits: Number of outer StratifiedKFold splits.
        calibration_cv: Internal CV folds for Platt calibration.
        random_state: Reproducibility seed.
        model_params: Optional classifier hyperparameter overrides.

    Returns:
        CVResult containing out-of-fold probabilities, per-fold metrics, and mean/std summary.
    """
    feature_cols = get_structured_feature_names(include_positive_feedback)
    X = train_df[feature_cols].reset_index(drop=True)
    y = train_df[TARGET_COL].to_numpy(dtype=int)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_proba = np.zeros(len(X), dtype=float)
    fold_rows: list[dict[str, float | int]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X, y), start=1):
        est = build_baseline_pipeline(
            model_type=model_type,
            include_positive_feedback=include_positive_feedback,
            use_smote=use_smote,
            calibrate=calibrate,
            calibration_cv=calibration_cv,
            random_state=random_state,
            model_params=model_params,
        )
        est.fit(X.iloc[tr_idx], y[tr_idx])
        val_proba = est.predict_proba(X.iloc[val_idx])[:, 1]
        oof_proba[val_idx] = val_proba

        metrics = compute_binary_metrics(y[val_idx], val_proba)
        fold_rows.append({"fold": fold_idx, **metrics})

    fold_df = pd.DataFrame(fold_rows)
    summary = {
        f"{col}_mean": float(fold_df[col].mean())
        for col in fold_df.columns
        if col != "fold"
    }
    summary.update(
        {
            f"{col}_std": float(fold_df[col].std(ddof=1))
            for col in fold_df.columns
            if col != "fold"
        }
    )

    tag = f"{model_type}{'_smote' if use_smote else ''}{'_platt' if calibrate else '_uncal'}"
    return CVResult(
        model_name=tag,
        oof_proba_pos=oof_proba,
        fold_metrics=fold_df,
        summary_metrics=summary,
    )


def fit_and_evaluate_baseline(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model_type: ModelType = "xgboost",
    include_positive_feedback: bool = True,
    use_smote: bool = True,
    calibrate: bool = True,
    calibration_cv: int = 5,
    random_state: int = 42,
    model_params: dict[str, Any] | None = None,
) -> tuple[ImbPipeline | CalibratedClassifierCV, np.ndarray, dict[str, float], str]:
    """Fit the final baseline on train_df and evaluate once on the held-out test_df.

    Args:
        train_df: Stratified training split.
        test_df: Held-out stratified test split.
        model_type: 'xgboost' or 'lightgbm'.
        include_positive_feedback: Retrospective framing (True) vs. submission-time (False).
        use_smote: Apply fold-internal SMOTE.
        calibrate: Wrap with Platt scaling.
        calibration_cv: Number of internal calibration folds.
        random_state: Reproducibility seed.
        model_params: Optional classifier hyperparameter overrides.

    Returns:
        Tuple of (fitted_estimator, test_proba_pos, test_metrics_dict, classification_report_str).
    """
    feature_cols = get_structured_feature_names(include_positive_feedback)
    X_train, y_train = train_df[feature_cols], train_df[TARGET_COL].to_numpy(dtype=int)
    X_test, y_test = test_df[feature_cols], test_df[TARGET_COL].to_numpy(dtype=int)

    estimator = build_baseline_pipeline(
        model_type=model_type,
        include_positive_feedback=include_positive_feedback,
        use_smote=use_smote,
        calibrate=calibrate,
        calibration_cv=calibration_cv,
        random_state=random_state,
        model_params=model_params,
    )
    estimator.fit(X_train, y_train)

    test_proba_pos = estimator.predict_proba(X_test)[:, 1]
    test_metrics = compute_binary_metrics(y_test, test_proba_pos)
    y_pred = (test_proba_pos >= 0.5).astype(int)
    report = classification_report(
        y_test,
        y_pred,
        target_names=["Not Recommended (0)", "Recommended (1)"],
        digits=4,
        zero_division=0,
    )
    return estimator, test_proba_pos, test_metrics, report
