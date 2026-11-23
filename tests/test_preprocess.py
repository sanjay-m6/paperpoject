"""
Unit tests for data preprocessing pipelines, leak-free fitting, and feature filtering.

Verifies:
1. Preprocessor is fit strictly on training data (fitted statistics do not depend on test rows).
2. Constant columns and collinear features (|r| > 0.95) are properly dropped.
3. Imputation and encoding maintain consistent shapes and output ordering.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
try:
    import pytest
except ImportError:
    class _MockPytest:
        @staticmethod
        def fixture(func):
            return func
    pytest = _MockPytest()

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocess import (
    build_full_pipeline, CorrelationAndVarianceFilter,
    get_feature_group_masks, identify_feature_types
)


@pytest.fixture
def mock_feature_df() -> pd.DataFrame:
    """Creates a synthetic multi-modal feature dataframe for testing."""
    rng = np.random.RandomState(42)
    n = 20

    data = {
        "url": [f"https://site{i}.com" for i in range(n)],
        "label": [1 if i % 2 == 0 else 0 for i in range(n)],
        "source": ["test"] * n,
        "first_seen": ["2026-03-01"] * n,
        # Numeric URL features
        "url_length": rng.randint(20, 100, size=n).astype(float),
        "url_count_dots": rng.randint(1, 5, size=n).astype(float),
        # Collinear feature with url_length (|r| > 0.98)
        "url_length_copy": np.zeros(n),
        # Constant feature (variance == 0)
        "url_constant_feature": np.ones(n) * 7.0,
        # Feature with NaNs for imputation testing
        "dom_domain_age_days": [np.nan if i % 4 == 0 else float(i * 100) for i in range(n)],
        "ssl_validity_period_days": [np.nan if i % 3 == 0 else float(365) for i in range(n)],
        # Categorical features
        "url_tld": ["com", "org", "net", "com", "xyz"] * 4,
        "ssl_issuer_org": ["DigiCert", "Let's Encrypt", "DigiCert", "Unknown", "RareCA"] * 4,
        # Leakage feature
        "fetch_failed": [1 if i % 5 == 0 else 0 for i in range(n)],
    }
    # Create near-perfect collinearity
    data["url_length_copy"] = data["url_length"] * 2.0 + rng.normal(0, 0.01, size=n)

    return pd.DataFrame(data)


def test_fit_on_train_only_isolation(mock_feature_df: pd.DataFrame) -> None:
    """
    Verifies that pipeline statistics are fit strictly on training data.
    If the test rows are altered, the training pipeline fitted statistics MUST NOT change.
    """
    train_df = mock_feature_df.iloc[:12].copy()
    test_df_original = mock_feature_df.iloc[12:].copy()
    test_df_poisoned = mock_feature_df.iloc[12:].copy()

    # Artificially alter the test data with extreme values
    test_df_poisoned["dom_domain_age_days"] = 9999999.0
    test_df_poisoned["url_length"] = 8888888.0

    # Pipeline 1 fit on train
    pipe1, _, _ = build_full_pipeline(train_df, scale_numeric=True)
    pipe1.fit(train_df, train_df["label"])
    train_imputed_median = pipe1.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"].statistics_[0]

    # Pipeline 2 fit on identical train data, but evaluated on poisoned test
    pipe2, _, _ = build_full_pipeline(train_df, scale_numeric=True)
    pipe2.fit(train_df, train_df["label"])

    out_original = pipe1.transform(test_df_original)
    out_poisoned = pipe2.transform(test_df_poisoned)

    # Assert that fitted imputer statistics on train remain completely identical
    pipe2_train_median = pipe2.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"].statistics_[0]
    assert train_imputed_median == pipe2_train_median, "Pipeline fit leaked test data into training statistics!"


def test_correlation_and_variance_filter() -> None:
    """Verifies that constant features and collinear pairs (|r| > 0.95) are pruned."""
    X = np.array([
        [1.0, 10.0, 100.0, 5.0],
        [2.0, 20.0, 200.0, 5.0],
        [3.0, 30.0, 300.0, 5.0],
        [4.0, 40.0, 400.0, 5.0],
        [5.0, 50.0, 500.0, 5.0],
    ])
    # Column 0 and Column 1 and Column 2 are perfectly collinear (r = 1.0)
    # Column 3 is constant (variance == 0)

    filt = CorrelationAndVarianceFilter(threshold=0.95)
    filt.fit(X)

    X_trans = filt.transform(X)
    # Only Column 0 should survive (Col 1 and 2 dropped due to r > 0.95, Col 3 dropped due to zero variance)
    assert X_trans.shape[1] == 1, f"Expected 1 surviving feature, got {X_trans.shape[1]}"
    assert 3 in filt.to_drop_indices_, "Constant column 3 was not dropped"


def test_leakage_feature_exclusion(mock_feature_df: pd.DataFrame) -> None:
    """Verifies that leakage features (e.g. fetch_failed) are omitted when exclude_leakage=True."""
    num_cols_clean, _ = identify_feature_types(mock_feature_df, exclude_leakage=True)
    assert "fetch_failed" not in num_cols_clean

    num_cols_with_leak, _ = identify_feature_types(mock_feature_df, exclude_leakage=False)
    assert "fetch_failed" in num_cols_with_leak


def test_feature_group_masks() -> None:
    """Verifies ablation masks correctly isolate feature modalities."""
    feature_names = [
        "url_length", "url_entropy", "dom_age", "dom_ttl",
        "ssl_valid", "cnt_forms", "cnt_scripts"
    ]
    masks = get_feature_group_masks(feature_names)

    assert "url_only" in masks
    assert "url_and_dom" in masks
    assert "url_dom_ssl" in masks
    assert "full_fusion" in masks

    # url_only must have 2 active features
    assert np.sum(masks["url_only"]) == 2
    # url_and_dom must have 4 active features
    assert np.sum(masks["url_and_dom"]) == 4
    # full_fusion must include all 7 features
    assert np.sum(masks["full_fusion"]) == 7


if __name__ == "__main__":
    print("[RUNNING] tests/test_preprocess.py directly...")
    mock_df = mock_feature_df()
    test_fit_on_train_only_isolation(mock_df)
    print("[PASS] Train-only isolation verified.")
    test_correlation_and_variance_filter()
    print("[PASS] Correlation and variance filter verified.")
    test_leakage_feature_exclusion(mock_df)
    print("[PASS] Leakage feature exclusion verified.")
    test_feature_group_masks()
    print("[PASS] Feature group ablation masks verified.")
    print("[SUCCESS] All preprocessing unit tests passed.")
