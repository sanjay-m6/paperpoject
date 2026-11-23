"""
Unit tests for split protocols and group-level domain isolation.

Verifies:
1. Holdout, 5-Fold, and Temporal splits exhibit ZERO group leakage.
2. Temporal splits guarantee test first_seen timestamps >= train timestamps.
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

from src.splits import (
    compute_groups, generate_holdout_split, generate_kfold_splits,
    generate_temporal_split, create_and_save_all_splits
)


@pytest.fixture
def sample_dataset() -> pd.DataFrame:
    """Creates a fixture dataset with multiple URLs per domain across time."""
    records = [
        # Domain 1 (alpha.com) - early 2026
        {"url": "https://alpha.com/login", "label": 1, "first_seen": "2026-01-15"},
        {"url": "https://alpha.com/verify", "label": 1, "first_seen": "2026-01-20"},
        # Domain 2 (beta.org) - early 2026
        {"url": "https://beta.org/home", "label": 0, "first_seen": "2026-02-10"},
        {"url": "https://beta.org/about", "label": 0, "first_seen": "2026-02-15"},
        # Domain 3 (gamma.net) - mid 2026
        {"url": "https://gamma.net/auth", "label": 1, "first_seen": "2026-04-05"},
        {"url": "https://gamma.net/update", "label": 1, "first_seen": "2026-04-10"},
        # Domain 4 (delta.io) - mid 2026
        {"url": "https://delta.io/app", "label": 0, "first_seen": "2026-05-12"},
        # Domain 5 (shared hosting 1 on github.io) - mid 2026
        {"url": "https://user1.github.io/page", "label": 1, "first_seen": "2026-06-01"},
        # Domain 6 (shared hosting 2 on github.io) - late 2026
        {"url": "https://user2.github.io/secure", "label": 1, "first_seen": "2026-07-20"},
        # Domain 7 (zeta.com) - late 2026 (Zero-day candidate)
        {"url": "https://zeta.com/signin", "label": 1, "first_seen": "2026-08-15"},
        # Domain 8 (theta.com) - late 2026 (Zero-day benign candidate)
        {"url": "https://theta.com/portal", "label": 0, "first_seen": "2026-08-20"},
        {"url": "https://theta.com/index", "label": 0, "first_seen": "2026-08-25"},
    ]
    return pd.DataFrame(records)


def test_holdout_zero_group_leakage(sample_dataset: pd.DataFrame) -> None:
    """Asserts that no apex domain appears in both train and test holdout sets."""
    urls = sample_dataset["url"].tolist()
    y = sample_dataset["label"].to_numpy()
    groups = compute_groups(urls, shared_hosting={"github.io"})
    X_dummy = np.zeros((len(sample_dataset), 1))

    train_idx, test_idx = generate_holdout_split(X_dummy, y, groups)

    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    overlap = train_groups & test_groups

    assert len(overlap) == 0, f"Holdout split leaked groups between train and test: {overlap}"
    assert len(train_idx) > 0 and len(test_idx) > 0


def test_kfold_zero_group_leakage(sample_dataset: pd.DataFrame) -> None:
    """Asserts that no apex domain appears in both train and test across any fold."""
    urls = sample_dataset["url"].tolist()
    y = sample_dataset["label"].to_numpy()
    groups = compute_groups(urls, shared_hosting={"github.io"})
    X_dummy = np.zeros((len(sample_dataset), 1))

    folds = generate_kfold_splits(X_dummy, y, groups, n_splits=3)
    for fold_i, (train_idx, test_idx) in enumerate(folds):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        overlap = train_groups & test_groups
        assert len(overlap) == 0, f"Fold {fold_i} leaked groups: {overlap}"


def test_temporal_split_ordering_and_group_isolation(sample_dataset: pd.DataFrame) -> None:
    """Verifies that temporal test timestamps strictly follow train and no domain leaks."""
    urls = sample_dataset["url"].tolist()
    groups = compute_groups(urls, shared_hosting={"github.io"})

    train_idx, test_idx, cutoff = generate_temporal_split(
        sample_dataset, groups, cutoff_date="2026-07-01"
    )

    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    overlap = train_groups & test_groups
    assert len(overlap) == 0, f"Temporal split leaked domains: {overlap}"

    # Verify temporal ordering
    dates = pd.to_datetime(sample_dataset["first_seen"])
    max_train_date = dates.iloc[train_idx].max()
    min_test_date = dates.iloc[test_idx].min()

    assert min_test_date >= max_train_date, (
        f"Temporal leakage! min_test_date ({min_test_date}) < max_train_date ({max_train_date})"
    )


def test_splits_json_serialization(sample_dataset: pd.DataFrame, tmp_path: Path) -> None:
    """Verifies that all splits are correctly serialized to JSON."""
    json_path = tmp_path / "splits.json"
    splits_dict = create_and_save_all_splits(sample_dataset, output_path=json_path, cutoff_date="2026-07-01")

    assert json_path.exists()
    assert "holdout" in splits_dict
    assert "kfold" in splits_dict
    assert "temporal" in splits_dict
    assert "rolling_window" in splits_dict


if __name__ == "__main__":
    print("[RUNNING] tests/test_splits.py directly...")
    sample_df = sample_dataset()
    test_holdout_zero_group_leakage(sample_df)
    print("[PASS] Holdout zero group leakage verified.")
    test_kfold_zero_group_leakage(sample_df)
    print("[PASS] K-Fold zero group leakage verified.")
    test_temporal_split_ordering_and_group_isolation(sample_df)
    print("[PASS] Temporal ordering and domain isolation verified.")
    print("[SUCCESS] All split tests passed.")
