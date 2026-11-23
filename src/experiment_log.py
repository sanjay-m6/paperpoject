"""
Experiment logging module for recording model training metrics and runs.

Appends structured run metadata (parameters, metrics, random seed, split type)
to a centralized CSV ledger for comparative analysis and thesis reporting.
"""

import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional

from src.config import EXPERIMENTS_CSV


def log_experiment(
    model: str,
    params: Dict[str, Any],
    seed: int,
    split: str,
    metrics: Dict[str, Any],
    notes: str = "",
    csv_path: Optional[Path] = None,
) -> None:
    """
    Appends an experiment run entry to results/experiments.csv.
    Creates the ledger file and writes header columns if it does not yet exist.

    Args:
        model: Identifier of the algorithm or model architecture (e.g. 'StackingEnsemble').
        params: Dictionary of hyperparameters or training configurations.
        seed: Random seed utilized for reproducibility.
        split: Train/test split strategy used ('random_kfold', 'temporal_zero_day', etc.).
        metrics: Dictionary containing evaluated metrics (accuracy, precision, recall, f1, auc, fpr).
        notes: Optional qualitative annotations or experiment descriptions.
        csv_path: Optional path override for unit testing (defaults to EXPERIMENTS_CSV).
    """
    target_path: Path = csv_path if csv_path is not None else EXPERIMENTS_CSV
    target_path.parent.mkdir(parents=True, exist_ok=True)

    file_exists: bool = target_path.exists()

    headers = [
        "timestamp_utc",
        "model",
        "params",
        "seed",
        "split",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "fpr",
        "all_metrics",
        "notes",
    ]

    # Extract primary metrics with safe defaults
    accuracy = metrics.get("accuracy", "")
    precision = metrics.get("precision", "")
    recall = metrics.get("recall", "")
    f1 = metrics.get("f1", "")
    roc_auc = metrics.get("roc_auc", "")
    fpr = metrics.get("fpr", "")

    current_timestamp: str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    row = [
        current_timestamp,
        model,
        json.dumps(params, sort_keys=True),
        seed,
        split,
        accuracy,
        precision,
        recall,
        f1,
        roc_auc,
        fpr,
        json.dumps(metrics, sort_keys=True),
        notes,
    ]

    with open(target_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists or target_path.stat().st_size == 0:
            writer.writerow(headers)
        writer.writerow(row)
