"""
Split generation module for Phishing Detection Framework.

Constructs three evaluation protocols with strict group-level domain isolation:
1. Stratified 80/20 Holdout (domain-grouped).
2. Stratified 5-fold Cross-Validation (StratifiedGroupKFold by apex domain).
3. Temporal Split: Chronological partition testing zero-day generalization.
   Includes a rolling-window forward testing variant.

Guarantees:
- Zero group leakage (the same apex domain never appears in both train and test).
- Serializes split index dictionaries to data/features/splits.json.
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Tuple, Set, Optional
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.config import SEED, SPLITS_JSON, TEMPORAL_CUTOFF_DATE
from src.clean_data import extract_domain_info, load_shared_hosting_domains
from src.logger import get_logger

logger = get_logger("Splits", log_file_name="splits.log")


def get_group_key(url: str, shared_hosting: Set[str]) -> str:
    """
    Computes group identifier for cross-validation:
    Full hostname for shared-hosting sites, apex registered domain otherwise.
    """
    reg_domain, full_host = extract_domain_info(url)
    if reg_domain in shared_hosting:
        return full_host.lower() if full_host else url.lower()
    return reg_domain.lower() if reg_domain else full_host.lower()


def compute_groups(urls: List[str], shared_hosting: Optional[Set[str]] = None) -> np.ndarray:
    """Computes group keys for all URLs in dataset."""
    if shared_hosting is None:
        shared_hosting = load_shared_hosting_domains()
    return np.array([get_group_key(u, shared_hosting) for u in urls])


def generate_holdout_split(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int = SEED,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates a stratified 80/20 train/test holdout split with zero group leakage.
    Uses Fold 0 of a 5-fold StratifiedGroupKFold.
    """
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(X, y, groups=groups))

    # Verification: Assert zero group leakage
    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    overlap = train_groups & test_groups
    assert len(overlap) == 0, f"Group leakage detected in holdout split! Overlapping groups: {overlap}"

    return train_idx, test_idx


def generate_kfold_splits(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int = 5,
    seed: int = SEED,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Generates Stratified 5-Fold Cross-Validation splits grouped by apex domain.
    """
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []

    for fold_num, (train_idx, test_idx) in enumerate(sgkf.split(X, y, groups=groups)):
        train_groups = set(groups[train_idx])
        test_groups = set(groups[test_idx])
        overlap = train_groups & test_groups
        assert len(overlap) == 0, f"Group leakage in fold {fold_num}! Overlap: {overlap}"
        folds.append((train_idx, test_idx))

    return folds


def generate_temporal_split(
    df: pd.DataFrame,
    groups: np.ndarray,
    cutoff_date: Optional[str] = None,
    min_test_ratio: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Generates chronological forward-testing split:
    Train on first_seen < cutoff_date, Test on first_seen >= cutoff_date.
    Enforces that domains seen in the training period are pruned from the test set
    to avoid historical contamination of zero-day evaluations.

    Args:
        df: DataFrame containing 'first_seen' and 'label'.
        groups: Group array matching df rows.
        cutoff_date: Optional date string ('YYYY-MM-DD'). If None, dynamically selected.
        min_test_ratio: Minimum fraction of dataset required in the test partition.

    Returns:
        (train_idx, test_idx, selected_cutoff_date)
    """
    date_series = pd.to_datetime(df["first_seen"], errors="coerce")
    valid_dates = date_series.dropna().sort_values()

    if len(valid_dates) == 0:
        raise ValueError("No valid 'first_seen' dates found for temporal splitting.")

    # Determine cutoff date if not provided or invalid
    if cutoff_date is None or cutoff_date not in date_series.values:
        # Choose date at (1 - min_test_ratio) quantile
        target_quantile = 1.0 - min_test_ratio
        cutoff_dt = valid_dates.quantile(target_quantile)
        cutoff_date = cutoff_dt.strftime("%Y-%m-%d")

    cutoff_ts = pd.to_datetime(cutoff_date)

    # Initial partition based on timestamps
    raw_train_mask = date_series < cutoff_ts
    raw_test_mask = date_series >= cutoff_ts

    train_indices = np.where(raw_train_mask)[0]
    candidate_test_indices = np.where(raw_test_mask)[0]

    # Enforce Group Leakage Defense:
    # If a domain was registered or seen in train, remove it from test
    train_domain_set = set(groups[train_indices])
    pruned_test_indices = [
        idx for idx in candidate_test_indices
        if groups[idx] not in train_domain_set
    ]

    test_indices = np.array(pruned_test_indices, dtype=int)

    # Safety Assertions
    train_groups = set(groups[train_indices])
    test_groups = set(groups[test_indices])
    overlap = train_groups & test_groups
    assert len(overlap) == 0, f"Domain leakage in temporal split! Overlapping: {overlap}"

    # Verify temporal ordering
    max_train_date = date_series.iloc[train_indices].max()
    min_test_date = date_series.iloc[test_indices].min()
    assert min_test_date >= max_train_date or min_test_date >= cutoff_ts, (
        f"Temporal leakage! Min test date ({min_test_date}) is earlier than max train date ({max_train_date})"
    )

    logger.info(
        f"Temporal Split ({cutoff_date}): Train={len(train_indices)} samples, "
        f"Test={len(test_indices)} samples."
    )
    return train_indices, test_indices, cutoff_date


def generate_rolling_window_splits(
    df: pd.DataFrame,
    groups: np.ndarray,
) -> List[Dict[str, Any]]:
    """
    Generates rolling-window chronological splits:
    Trains on months 1..k, tests on month k+1.
    """
    date_series = pd.to_datetime(df["first_seen"], errors="coerce")
    month_series = date_series.dt.to_period("M").astype(str)
    unique_months = sorted(month_series.dropna().unique())

    rolling_splits = []
    if len(unique_months) < 2:
        return rolling_splits

    for i in range(1, len(unique_months)):
        train_months = unique_months[:i]
        test_month = unique_months[i]

        train_mask = month_series.isin(train_months)
        test_mask = month_series == test_month

        train_idx = np.where(train_mask)[0]
        test_candidates = np.where(test_mask)[0]

        # Prevent domain leakage across windows
        seen_domains = set(groups[train_idx])
        valid_test_idx = np.array([idx for idx in test_candidates if groups[idx] not in seen_domains], dtype=int)

        if len(valid_test_idx) > 0 and len(train_idx) > 0:
            rolling_splits.append({
                "window": i,
                "train_months": train_months,
                "test_month": test_month,
                "train_indices": train_idx.tolist(),
                "test_indices": valid_test_idx.tolist(),
            })

    return rolling_splits


def create_and_save_all_splits(
    df: pd.DataFrame,
    output_path: Path = SPLITS_JSON,
    cutoff_date: Optional[str] = TEMPORAL_CUTOFF_DATE,
) -> Dict[str, Any]:
    """
    Generates all three splitting protocols, asserts group isolation,
    and serializes the indices to JSON.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    urls = df["url"].tolist()
    y = df["label"].to_numpy(dtype=int)
    X_dummy = np.zeros((len(df), 1))
    groups = compute_groups(urls)

    # 1. Stratified 80/20 Holdout
    holdout_train, holdout_test = generate_holdout_split(X_dummy, y, groups)

    # 2. Stratified 5-Fold Cross Validation
    kfold_splits = generate_kfold_splits(X_dummy, y, groups, n_splits=5)
    kfold_data = [
        {"fold": fold, "train_indices": tr.tolist(), "test_indices": te.tolist()}
        for fold, (tr, te) in enumerate(kfold_splits)
    ]

    # 3. Temporal Split
    temp_train, temp_test, selected_cutoff = generate_temporal_split(df, groups, cutoff_date=cutoff_date)

    # 4. Rolling-Window Variant
    rolling_splits = generate_rolling_window_splits(df, groups)

    splits_dict: Dict[str, Any] = {
        "metadata": {
            "total_samples": len(df),
            "seed": SEED,
            "temporal_cutoff": selected_cutoff,
        },
        "holdout": {
            "train_indices": holdout_train.tolist(),
            "test_indices": holdout_test.tolist(),
            "train_size": len(holdout_train),
            "test_size": len(holdout_test),
        },
        "kfold": kfold_data,
        "temporal": {
            "cutoff_date": selected_cutoff,
            "train_indices": temp_train.tolist(),
            "test_indices": temp_test.tolist(),
            "train_size": len(temp_train),
            "test_size": len(temp_test),
        },
        "rolling_window": rolling_splits,
    }

    with open(output_path, mode="w", encoding="utf-8") as f:
        json.dump(splits_dict, f, indent=2)

    logger.info(f"All split definitions verified and saved to {output_path}")
    return splits_dict
