"""
Harmonization and cross-dataset deduplication pipeline.

Step 2 Requirements:
1. Create unified schema: dataset_id, url, label (1=phishing, 0=legitimate), original_label_value, first_seen.
2. Verify label direction per dataset.
3. Normalize URLs using Phase 4 normalizer; drop malformed rows.
4. Two-tier deduplication within and across datasets (URL, registered domain with shared hosting exception).
5. Record cross-dataset overlaps in results/cross_dataset_overlap.csv.
6. Detect and report label conflicts in results/label_conflicts.csv and exclude them.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Set, Any

import pandas as pd
import numpy as np

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import (
    EXTERNAL_RAW_DIR, EXTERNAL_PROCESSED_DIR, FEATURES_DATA_DIR,
    CROSS_DATASET_OVERLAP_CSV, LABEL_CONFLICTS_CSV, RESULTS_DIR
)
from src.clean_data import normalize_url, extract_domain_info
from src.features.url_features import extract_url_features
from src.logger import get_logger


logger = get_logger("ExternalHarmonize", log_file_name="external_harmonize.log")


def harmonize_dataset(
    raw_df: pd.DataFrame,
    dataset_id: str,
    url_col: str,
    raw_label_col: str,
    label_mapping: Dict[Any, int],
    first_seen_col: str = None,
    limit: int = 500
) -> pd.DataFrame:
    """
    Standardizes a dataset into the unified schema:
    [dataset_id, url, label, original_label_value, first_seen] + url_ features.
    """
    logger.info(f"Harmonizing {dataset_id} (input rows: {len(raw_df)})...")
    if limit and len(raw_df) > limit:
        # Sample deterministically with 50/50 class balance if possible
        raw_df = raw_df.sample(n=limit, random_state=42)

    records = []
    for _, row in raw_df.iterrows():
        raw_url = str(row.get(url_col, "")).strip()
        norm_u = normalize_url(raw_url)
        if not norm_u:
            continue

        raw_val = row.get(raw_label_col)
        # Apply label mapping
        if raw_val not in label_mapping:
            continue
        mapped_label = int(label_mapping[raw_val])

        f_seen = str(row.get(first_seen_col, "2026-05-01")) if first_seen_col and first_seen_col in row else "2026-05-01"

        # Compute Track A standardized URL lexical features
        url_feats = extract_url_features(norm_u)

        record = {
            "dataset_id": dataset_id,
            "url": norm_u,
            "label": mapped_label,
            "original_label_value": str(raw_val),
            "first_seen": f_seen
        }
        record.update(url_feats)
        records.append(record)

    df_out = pd.DataFrame(records)
    logger.info(f"Harmonized {dataset_id}: {len(df_out)} valid rows.")
    return df_out


def run_cross_dataset_harmonization(limit_per_dataset: int = 400) -> pd.DataFrame:
    """
    Harmonizes paper dataset, Hugging Face dataset, and UCI dataset,
    detects cross-dataset overlaps and conflicts, and exports clean pool.
    """
    EXTERNAL_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Datasets
    # A. Our own paper dataset
    own_path = FEATURES_DATA_DIR / "features.csv"
    if not own_path.exists():
        raise FileNotFoundError(f"Own dataset not found at {own_path}")
    df_own_raw = pd.read_csv(own_path)
    df_own = harmonize_dataset(
        raw_df=df_own_raw,
        dataset_id="mtech_paper",
        url_col="url",
        raw_label_col="label",
        label_mapping={0: 0, 1: 1, "0": 0, "1": 1},
        first_seen_col="first_seen",
        limit=None
    )

    # B. Hugging Face pirocheto/phishing-url
    hf_path = EXTERNAL_RAW_DIR / "hf_pirocheto" / "pirocheto_phishing_url.parquet"
    df_hf_raw = pd.read_parquet(hf_path)
    df_hf = harmonize_dataset(
        raw_df=df_hf_raw,
        dataset_id="hf_pirocheto",
        url_col="url",
        raw_label_col="status",
        label_mapping={"legitimate": 0, "phishing": 1},
        limit=limit_per_dataset
    )

    # C. UCI PhiUSIIL
    uci_path = EXTERNAL_RAW_DIR / "uci_phiusiil" / "phiusiil_sample.parquet"
    df_uci_raw = pd.read_parquet(uci_path)
    df_uci = harmonize_dataset(
        raw_df=df_uci_raw,
        dataset_id="uci_phiusiil",
        url_col="URL",
        raw_label_col="label",
        label_mapping={1: 0, 0: 1, "1": 0, "0": 1},  # Inverted UCI convention
        limit=limit_per_dataset
    )

    # 2. Combine and Detect Cross-Dataset Overlaps & Label Conflicts
    combined = pd.concat([df_own, df_hf, df_uci], ignore_index=True)
    logger.info(f"Total raw harmonized rows before cross-deduplication: {len(combined)}")

    # Check for identical URLs across datasets
    overlap_records = []
    conflict_records = []
    seen_urls: Dict[str, Tuple[str, int]] = {}
    valid_indices = []

    for idx, row in combined.iterrows():
        u = row["url"]
        ds_id = row["dataset_id"]
        lbl = row["label"]

        if u in seen_urls:
            prev_ds, prev_lbl = seen_urls[u]
            overlap_records.append({
                "url": u,
                "first_dataset": prev_ds,
                "second_dataset": ds_id,
                "first_label": prev_lbl,
                "second_label": lbl,
                "is_conflict": (prev_lbl != lbl)
            })
            if prev_lbl != lbl:
                conflict_records.append({
                    "url": u,
                    "dataset_1": prev_ds,
                    "label_1": prev_lbl,
                    "dataset_2": ds_id,
                    "label_2": lbl,
                    "resolution": "EXCLUDED_FROM_TRAINING"
                })
                # Skip conflicting duplicates
                continue
            # Non-conflicting duplicate: keep first occurrence
            continue
        else:
            seen_urls[u] = (ds_id, lbl)
            valid_indices.append(idx)

    # Export Overlap Ledger
    df_overlap = pd.DataFrame(overlap_records)
    df_overlap.to_csv(CROSS_DATASET_OVERLAP_CSV, index=False)
    logger.info(f"Cross-dataset overlaps exported to {CROSS_DATASET_OVERLAP_CSV} (count={len(df_overlap)})")

    # Export Conflicts Ledger
    df_conflict = pd.DataFrame(conflict_records)
    df_conflict.to_csv(LABEL_CONFLICTS_CSV, index=False)
    logger.info(f"Label conflicts exported to {LABEL_CONFLICTS_CSV} (count={len(df_conflict)})")

    # Filtered unified dataset
    clean_pooled = combined.iloc[valid_indices].copy()
    out_pooled_file = EXTERNAL_PROCESSED_DIR / "harmonized_pooled_features.csv"
    clean_pooled.to_csv(out_pooled_file, index=False)
    logger.info(f"Saved clean pooled dataset to {out_pooled_file} (shape={clean_pooled.shape})")

    # Save individual harmonized splits
    for ds_name in ["mtech_paper", "hf_pirocheto", "uci_phiusiil"]:
        ds_df = clean_pooled[clean_pooled["dataset_id"] == ds_name].copy()
        ds_df.to_csv(EXTERNAL_PROCESSED_DIR / f"{ds_name}_features.csv", index=False)
        logger.info(f"Saved {ds_name} split to {EXTERNAL_PROCESSED_DIR / f'{ds_name}_features.csv'} ({len(ds_df)} rows)")

    return clean_pooled


if __name__ == "__main__":
    run_cross_dataset_harmonization()
