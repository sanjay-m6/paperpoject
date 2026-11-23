"""
Batch feature engineering execution script with resumable progress.

Reads data/clean/dataset.csv, processes URLs through the extraction pipeline
using a thread pool, logs fetch failures per class, and serializes
results to data/features/features.csv.
"""

import csv
import sys
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Set

from src.config import CLEAN_DATA_DIR, FEATURES_DATA_DIR
from src.features.pipeline import extract_all
from src.logger import get_logger

logger = get_logger("BuildFeatures", log_file_name="build_features.log")


def build_features(
    input_csv: Path,
    output_csv: Path,
    limit: Optional[int] = None,
    num_workers: int = 8,
    fetch_content: bool = True,
) -> Path:
    """
    Extracts features for all samples in input_csv and writes to output_csv.
    Supports crash-resume by reading previously extracted URLs.

    Args:
        input_csv: Path to clean dataset (e.g. data/clean/dataset.csv).
        output_csv: Path to output features file (e.g. data/features/features.csv).
        limit: Optional maximum number of rows to process (e.g. 200 for smoke runs).
        num_workers: Size of concurrent thread pool.
        fetch_content: Whether to perform live network fetches.

    Returns:
        Path to generated features.csv.
    """
    FEATURES_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        raise FileNotFoundError(f"Clean dataset not found at {input_csv}")

    # Read input records
    with open(input_csv, mode="r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))

    if limit is not None:
        reader = reader[:limit]

    total_records = len(reader)
    logger.info(f"Loaded {total_records} records to process from {input_csv}")

    # Resume support: identify existing extracted URLs
    processed_urls: Set[str] = set()
    existing_fieldnames: List[str] = []

    if output_csv.exists() and output_csv.stat().st_size > 0:
        with open(output_csv, mode="r", encoding="utf-8") as f:
            existing_reader = csv.DictReader(f)
            existing_fieldnames = existing_reader.fieldnames or []
            for row in existing_reader:
                processed_urls.add(row.get("url", ""))
        logger.info(f"Resuming feature extraction: {len(processed_urls)} URLs already processed.")

    records_to_process = [r for r in reader if r.get("url", "") not in processed_urls]
    logger.info(f"Remaining URLs to extract: {len(records_to_process)}")

    if not records_to_process:
        logger.info("All requested records have already been processed.")
        return output_csv

    # Process first sample to determine unified fieldnames if starting fresh
    if not existing_fieldnames:
        sample_feat = extract_all(records_to_process[0]["url"], fetch_content=fetch_content)
        # Retain original dataset metadata columns
        base_cols = ["url", "label", "source", "first_seen"]
        feature_cols = [k for k in sample_feat.keys() if k != "url"]
        existing_fieldnames = base_cols + sorted(feature_cols)

        with open(output_csv, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=existing_fieldnames, extrasaction="ignore")
            writer.writeheader()

    # Track failure rates per class
    phish_total = 0
    phish_failures = 0
    legit_total = 0
    legit_failures = 0

    def process_row(row_data: Dict[str, Any]) -> Dict[str, Any]:
        url = row_data["url"]
        fused = extract_all(url, fetch_content=fetch_content)
        fused["url"] = url
        fused["label"] = row_data.get("label", 0)
        fused["source"] = row_data.get("source", "")
        fused["first_seen"] = row_data.get("first_seen", "")
        return fused

    with open(output_csv, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=existing_fieldnames, extrasaction="ignore")

        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            future_to_row = {
                executor.submit(process_row, row): row for row in records_to_process
            }

            for idx, future in enumerate(as_completed(future_to_row), 1):
                try:
                    result = future.result()
                    writer.writerow(result)
                    f.flush()

                    lbl = int(result["label"])
                    failed = int(result.get("fetch_failed", 0))

                    if lbl == 1:
                        phish_total += 1
                        if failed:
                            phish_failures += 1
                    else:
                        legit_total += 1
                        if failed:
                            legit_failures += 1

                    if idx % 50 == 0 or idx == len(records_to_process):
                        logger.info(f"Processed {idx}/{len(records_to_process)} URLs...")
                except Exception as e:
                    logger.error(f"Error processing future: {e}")

    # Summary Failure Audit
    logger.info("=== Feature Extraction Summary ===")
    if phish_total > 0:
        logger.info(
            f"Phishing Samples Fetch Failure: {phish_failures}/{phish_total} "
            f"({phish_failures / phish_total * 100:.2f}%)"
        )
    if legit_total > 0:
        logger.info(
            f"Legitimate Samples Fetch Failure: {legit_failures}/{legit_total} "
            f"({legit_failures / legit_total * 100:.2f}%)"
        )

    return output_csv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract features from dataset.csv")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of rows to extract")
    parser.add_argument("--workers", type=int, default=8, help="Number of worker threads")
    parser.add_argument("--no-network", action="store_true", help="Disable network fetches")
    args = parser.parse_args()

    in_file = CLEAN_DATA_DIR / "dataset.csv"
    out_file = FEATURES_DATA_DIR / "features.csv"

    build_features(
        input_csv=in_file,
        output_csv=out_file,
        limit=args.limit,
        num_workers=args.workers,
        fetch_content=not args.no_network,
    )
