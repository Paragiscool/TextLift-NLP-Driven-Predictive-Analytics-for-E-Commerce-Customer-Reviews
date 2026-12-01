"""Formal statistical significance testing for TextLift.

Implements nested-model Likelihood-Ratio (LR) tests using maximum-likelihood
logistic regression (`statsmodels.Logit`) to test whether unstructured review
text representations (PCA-reduced Sentence-BERT embeddings, TF-IDF+SVD, or
both) add statistically significant predictive signal beyond cheap structured
features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.linalg import qr
from scipy.stats import chi2
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import (
    CATEGORICAL_FEATURES,
    NUMERIC_BASE_FEATURES,
    RETROSPECTIVE_COL,
    TARGET_COL,
)


@dataclass
class LRTestResult:
    """Structured results from a nested-model Likelihood-Ratio test."""

    comparison_name: str
    n_obs: int
    df_null: int
    df_full: int
    df_diff: int
    llf_null: float
    llf_full: float
    lr_statistic: float
    p_value: float
    log10_p_value: float
    pseudo_r2_null: float
    pseudo_r2_full: float
    aic_null: float
    aic_full: float
    bic_null: float
    bic_full: float
    converged_null: bool
    converged_full: bool

    def format_p_value(self) -> str:
        """Return a readable p-value string without misleading '0.0000' or '-inf'."""
        if self.p_value > 1e-4:
            return f"{self.p_value:.4f}"
        if self.p_value > 0.0:
            return f"{self.p_value:.2e}"
        if np.isfinite(self.log10_p_value):
            return f"< 1e-300 (10^{self.log10_p_value:.1f})"
        return "< 1e-300"

    def to_summary_dict(self) -> dict[str, Any]:
        """Convert key statistics into a flat dictionary for reporting tables."""
        return {
            "Comparison": self.comparison_name,
            "n_obs": self.n_obs,
            "df_diff": self.df_diff,
            "LL_null": round(self.llf_null, 2),
            "LL_full": round(self.llf_full, 2),
            "LR_stat": round(self.lr_statistic, 2),
            "p_value": self.format_p_value(),
            "Pseudo_R2_null": round(self.pseudo_r2_null, 4),
            "Pseudo_R2_full": round(self.pseudo_r2_full, 4),
            "Delta_AIC": round(self.aic_full - self.aic_null, 2),
            "Delta_BIC": round(self.bic_full - self.bic_null, 2),
            "Significant_0.001": bool(self.p_value < 0.001),
        }


def _drop_collinear_columns(
    X: np.ndarray,
    feature_names: list[str],
    tol: float = 1e-10,
) -> tuple[np.ndarray, list[str]]:
    """Drop linearly dependent columns (including intercept collinearity) via pivoted QR.

    Because Division -> Department -> Class is a nested hierarchy, one-hot
    encoding all three introduces exact collinearity even with `drop='first'`.
    Checking rank on the mean-centered matrix guarantees `[1, X]` is full rank.
    """
    X_centered = X - X.mean(axis=0, keepdims=True)
    _, R, piv = qr(X_centered, mode="economic", pivoting=True)
    rank = int(np.sum(np.abs(np.diag(R)) > tol))
    keep_idx = sorted(int(i) for i in piv[:rank])
    return X[:, keep_idx], [feature_names[i] for i in keep_idx]


def build_logit_structured_matrix(
    df: pd.DataFrame,
    include_positive_feedback: bool = True,
    min_category_frequency: int = 25,
) -> tuple[np.ndarray, list[str]]:
    """Build a full-rank structured design matrix suitable for unregularized MLE Logit.

    Uses `drop='first'`, pools ultra-rare categories (`min_frequency`), and
    removes hierarchical dummy collinearity via pivoted QR so Newton-Raphson
    MLE converges with a well-conditioned Hessian.

    Args:
        df: Cleaned reviews DataFrame (typically train_df).
        include_positive_feedback: Retrospective framing (True) vs. submission-time (False).
        min_category_frequency: Minimum row count for a category to keep its own dummy.

    Returns:
        Tuple of (full_rank_design_matrix_without_intercept, kept_feature_names).
    """
    num_cols = list(NUMERIC_BASE_FEATURES)
    if include_positive_feedback:
        num_cols.append(RETROSPECTIVE_COL)
    cat_cols = list(CATEGORICAL_FEATURES)

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(
                    drop="first",
                    min_frequency=min_category_frequency,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ),
                cat_cols,
            ),
        ],
        remainder="drop",
    )

    X_raw = np.asarray(preprocessor.fit_transform(df[num_cols + cat_cols]), dtype=np.float64)
    raw_names = list(preprocessor.get_feature_names_out())
    return _drop_collinear_columns(X_raw, raw_names)


def reduce_embeddings_pca(
    train_embeddings: np.ndarray,
    test_embeddings: np.ndarray | None = None,
    n_components: int = 20,
    standardize_pcs: bool = True,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray | None, PCA, float]:
    """Fit PCA strictly on training embeddings and optionally project test embeddings.

    Args:
        train_embeddings: Training embedding matrix (e.g., 384-dim SBERT).
        test_embeddings: Optional test embedding matrix to project with the same PCA.
        n_components: Number of principal components to retain.
        standardize_pcs: Z-score each PC (fit on train) for numerical stability in MLE.
        random_state: Seed for PCA reproducibility.

    Returns:
        Tuple of (train_pcs, test_pcs_or_None, fitted_pca, total_explained_variance_ratio).
    """
    pca = PCA(n_components=n_components, random_state=random_state)
    train_pcs = pca.fit_transform(train_embeddings).astype(np.float64)
    test_pcs = (
        pca.transform(test_embeddings).astype(np.float64)
        if test_embeddings is not None
        else None
    )

    if standardize_pcs:
        scaler = StandardScaler()
        train_pcs = scaler.fit_transform(train_pcs)
        if test_pcs is not None:
            test_pcs = scaler.transform(test_pcs)

    explained_var = float(pca.explained_variance_ratio_.sum())
    return train_pcs, test_pcs, pca, explained_var


def _fit_mle_logit(y: np.ndarray, X: np.ndarray) -> sm.discrete.discrete_model.BinaryResultsWrapper:
    """Fit unregularized MLE logistic regression with an intercept and BFGS fallback."""
    X_const = sm.add_constant(np.asarray(X, dtype=np.float64), has_constant="add")
    model = sm.Logit(np.asarray(y, dtype=np.float64), X_const)
    try:
        res = model.fit(method="newton", maxiter=100, disp=False)
        if not res.mle_retvals.get("converged", False):
            res = model.fit(method="bfgs", maxiter=500, disp=False)
    except (np.linalg.LinAlgError, ValueError):
        res = model.fit(method="bfgs", maxiter=500, disp=False)
    return res


def run_likelihood_ratio_test(
    y: np.ndarray | pd.Series,
    X_null: np.ndarray,
    X_added: np.ndarray,
    comparison_name: str = "Structured vs. Structured + Text",
) -> LRTestResult:
    """Run a classical nested-model Likelihood-Ratio test on two logistic models.

    Compares:
      - Null (reduced) model M0: Logit(y ~ 1 + X_null)
      - Full (augmented) model M1: Logit(y ~ 1 + X_null + X_added)

    Under H0 (all coefficients on X_added equal zero),
      LR = 2 * (llf_full - llf_null) ~ chi2(df = p_full - p_null).

    Args:
        y: Binary target vector (0/1).
        X_null: Reduced feature matrix (without intercept).
        X_added: Additional feature columns appended to form the nested full model.
        comparison_name: Descriptive label for reporting tables.

    Returns:
        LRTestResult containing log-likelihoods, LR statistic, p-value, AIC/BIC, and Pseudo-R2.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    X_null_arr = np.asarray(X_null, dtype=np.float64)
    X_added_arr = np.asarray(X_added, dtype=np.float64)

    if len(y_arr) != len(X_null_arr) or len(y_arr) != len(X_added_arr):
        raise ValueError("y, X_null, and X_added must have identical row counts.")

    X_full_arr = np.hstack([X_null_arr, X_added_arr])

    res_null = _fit_mle_logit(y_arr, X_null_arr)
    res_full = _fit_mle_logit(y_arr, X_full_arr)

    df_null = int(res_null.df_model)
    df_full = int(res_full.df_model)
    df_diff = df_full - df_null
    if df_diff <= 0:
        raise ValueError(
            f"Full model must have strictly more degrees of freedom than null "
            f"(got df_null={df_null}, df_full={df_full})."
        )

    lr_stat = float(max(0.0, 2.0 * (res_full.llf - res_null.llf)))
    p_val = float(chi2.sf(lr_stat, df_diff))
    log10_p = float(chi2.logsf(lr_stat, df_diff) / np.log(10.0))

    return LRTestResult(
        comparison_name=comparison_name,
        n_obs=int(len(y_arr)),
        df_null=df_null,
        df_full=df_full,
        df_diff=df_diff,
        llf_null=float(res_null.llf),
        llf_full=float(res_full.llf),
        lr_statistic=lr_stat,
        p_value=p_val,
        log10_p_value=log10_p,
        pseudo_r2_null=float(res_null.prsquared),
        pseudo_r2_full=float(res_full.prsquared),
        aic_null=float(res_null.aic),
        aic_full=float(res_full.aic),
        bic_null=float(res_null.bic),
        bic_full=float(res_full.bic),
        converged_null=bool(res_null.mle_retvals.get("converged", False)),
        converged_full=bool(res_full.mle_retvals.get("converged", False)),
    )


def run_textlift_lr_suite(
    train_df: pd.DataFrame,
    train_sbert: np.ndarray,
    train_tfidf_svd: np.ndarray | None = None,
    include_positive_feedback: bool = True,
    n_sbert_pcs: int = 20,
    n_tfidf_pcs: int = 20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, list[LRTestResult]]:
    """Run the full nested LR test suite for TextLift on the training split.

    Executes up to three nested hypothesis tests:
      1. Primary: Structured vs. Structured + SBERT-PCA (does review text add signal?)
      2. Classical arm: Structured vs. Structured + TF-IDF/SVD
      3. Incremental transformer test: Structured + TF-IDF/SVD vs. + SBERT-PCA
         (do transformer embeddings add signal beyond classical bag-of-words?)

    Args:
        train_df: Training DataFrame.
        train_sbert: Precomputed Sentence-BERT embeddings aligned with train_df.
        train_tfidf_svd: Optional TF-IDF+SVD matrix aligned with train_df.
        include_positive_feedback: Retrospective framing (True) vs. submission-time (False).
        n_sbert_pcs: Number of SBERT principal components for the LR test.
        n_tfidf_pcs: Number of leading TF-IDF+SVD components for the classical LR arm.
        random_state: Seed for PCA reproducibility.

    Returns:
        Tuple of (summary_DataFrame, list_of_LRTestResult_objects).
    """
    y = train_df[TARGET_COL].to_numpy(dtype=np.float64)
    X_struct, kept_names = build_logit_structured_matrix(
        train_df, include_positive_feedback=include_positive_feedback
    )
    print(f"Full-rank structured matrix: {X_struct.shape[1]} linearly independent features.")

    X_sbert_pcs, _, _, sbert_var = reduce_embeddings_pca(
        train_sbert, n_components=n_sbert_pcs, random_state=random_state
    )
    print(f"SBERT PCA({n_sbert_pcs}) captures {sbert_var:.2%} of embedding variance.")

    results: list[LRTestResult] = [
        run_likelihood_ratio_test(
            y=y,
            X_null=X_struct,
            X_added=X_sbert_pcs,
            comparison_name=f"Structured vs. + SBERT-PCA({n_sbert_pcs})",
        )
    ]

    if train_tfidf_svd is not None:
        k_svd = min(n_tfidf_pcs, train_tfidf_svd.shape[1])
        X_svd = StandardScaler().fit_transform(train_tfidf_svd[:, :k_svd].astype(np.float64))

        results.append(
            run_likelihood_ratio_test(
                y=y,
                X_null=X_struct,
                X_added=X_svd,
                comparison_name=f"Structured vs. + TF-IDF/SVD({k_svd})",
            )
        )
        results.append(
            run_likelihood_ratio_test(
                y=y,
                X_null=np.hstack([X_struct, X_svd]),
                X_added=X_sbert_pcs,
                comparison_name=f"Structured + TF-IDF/SVD({k_svd}) vs. + SBERT-PCA({n_sbert_pcs})",
            )
        )

    summary_df = pd.DataFrame([r.to_summary_dict() for r in results])
    return summary_df, results
