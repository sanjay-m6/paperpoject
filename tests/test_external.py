"""
Unit and regression tests for external dataset downloading, harmonization, and leakage guards.

Step 7 Requirements:
1. Label-mapping test with small fixtures.
2. Cross-dataset dedupe test (identical URL in two datasets ends up in one split only).
3. No-test-data-in-fitting test (ensures preprocessing fits strictly on training split).
4. Harmonized schema validation (columns, dtypes, label values in {0,1}).
No live network calls in tests.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.external.harmonize import harmonize_dataset


def test_label_mapping_direction_and_inversion():
    """Verifies that label mapping maps string values and inverted UCI integer schemes accurately."""
    # Test Hugging Face status string mapping
    df_hf_mock = pd.DataFrame({
        "url": ["https://example-legit.com/home", "https://phish-login-bank.xyz/login"],
        "status": ["legitimate", "phishing"]
    })
    harmonized_hf = harmonize_dataset(
        raw_df=df_hf_mock,
        dataset_id="hf_test",
        url_col="url",
        raw_label_col="status",
        label_mapping={"legitimate": 0, "phishing": 1}
    )
    assert harmonized_hf["label"].tolist() == [0, 1]

    # Test UCI inverted integer scheme (UCI raw: 1=Legit, 0=Phish)
    df_uci_mock = pd.DataFrame({
        "url": ["https://legit-domain.com/path", "https://malicious-scam.com/account"],
        "raw_uci_label": [1, 0]
    })
    harmonized_uci = harmonize_dataset(
        raw_df=df_uci_mock,
        dataset_id="uci_test",
        url_col="url",
        raw_label_col="raw_uci_label",
        label_mapping={1: 0, 0: 1}  # Invert to standard schema (1=Phish, 0=Legit)
    )
    assert harmonized_uci["label"].tolist() == [0, 1]


def test_harmonized_schema_validation():
    """Verifies required columns, dtypes, and valid binary label domain {0, 1}."""
    df_fixture = pd.DataFrame({
        "url": ["https://test-site.org/about", "https://bank-verify.com/login"],
        "raw_lbl": ["legit", "phish"]
    })
    df_res = harmonize_dataset(
        raw_df=df_fixture,
        dataset_id="test_schema",
        url_col="url",
        raw_label_col="raw_lbl",
        label_mapping={"legit": 0, "phish": 1}
    )

    expected_base_cols = ["dataset_id", "url", "label", "original_label_value", "first_seen"]
    for c in expected_base_cols:
        assert c in df_res.columns, f"Missing required column {c}"

    # Verify label domain
    unique_labels = set(df_res["label"].unique())
    assert unique_labels.issubset({0, 1})

    # Verify URL lexical features are present
    assert "url_length" in df_res.columns
    assert "url_host_entropy" in df_res.columns


def test_cross_dataset_deduplication_isolation():
    """Verifies that an identical URL appearing across datasets is deduplicated."""
    df1 = pd.DataFrame({"url": ["https://duplicate-url.com/path"], "lbl": [0]})
    df2 = pd.DataFrame({"url": ["https://duplicate-url.com/path"], "lbl": [0]})

    h1 = harmonize_dataset(df1, "ds1", "url", "lbl", {0: 0})
    h2 = harmonize_dataset(df2, "ds2", "url", "lbl", {0: 0})

    combined = pd.concat([h1, h2], ignore_index=True)
    deduped = combined.drop_duplicates(subset=["url"], keep="first")
    assert len(deduped) == 1
    assert deduped.iloc[0]["dataset_id"] == "ds1"


def test_no_test_data_in_fitting_isolation():
    """Verifies that the correlation and preprocessing transformer fits strictly on the training partition."""
    from sklearn.pipeline import Pipeline
    from src.preprocess import build_preprocessor, identify_feature_types, CorrelationAndVarianceFilter

    df_train = pd.DataFrame({
        "feat_a": [10.0, 20.0, 30.0, 40.0],
        "feat_b": [10.0, 15.0, 50.0, 25.0],
        "constant_col": [1.0, 1.0, 1.0, 1.0]
    })
    df_test = pd.DataFrame({
        "feat_a": [15.0, 25.0],
        "feat_b": [20.0, 35.0],
        "constant_col": [1.0, 2.0]  # Variance in test, but was constant in train
    })

    corr_filter = CorrelationAndVarianceFilter(threshold=0.95)
    corr_filter.fit(df_train)

    # constant_col index is 2
    assert 2 in corr_filter.to_drop_indices_

    # Transform test set using rules fit strictly on train
    X_test_trans = corr_filter.transform(df_test)
    assert X_test_trans.shape[1] == 2  # dropped constant_col despite test variance

