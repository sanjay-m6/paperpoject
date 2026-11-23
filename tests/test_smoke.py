"""
Smoke test suite for repository initialization and environment verification.

Verifies:
1. Availability and imports of all core ML, NLP, XAI, and web libraries.
2. Configuration constants, seed reproducibility, and directory structure.
3. Functional execution of experiment logger and file ledger persistence.
"""

import sys
import csv
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import pytest
except ImportError:
    pytest = None


def test_core_library_imports() -> None:
    """Verifies that all specified libraries in the research stack import cleanly."""
    import importlib
    
    required_packages = [
        "pandas",
        "numpy",
        "sklearn",
        "xgboost",
        "lightgbm",
        "shap",
        "optuna",
        "tldextract",
        "whois",
        "bs4",
        "requests",
        "matplotlib",
        "streamlit",
        "pytest",
        "joblib",
    ]
    
    missing_packages = []
    for pkg in required_packages:
        try:
            importlib.import_module(pkg)
        except ImportError:
            missing_packages.append(pkg)
            
    assert not missing_packages, f"Missing required packages in virtual environment: {missing_packages}"


def test_config_constants_and_paths() -> None:
    """Verifies that config values, seed, and paths are properly defined and accessible."""
    from src.config import (
        BASE_DIR, DATA_DIR, RAW_DATA_DIR, CLEAN_DATA_DIR, FEATURES_DATA_DIR,
        MODELS_DIR, RESULTS_DIR, FIGURES_DIR, LOGS_DIR, SEED, HTTP_TIMEOUT_SECONDS,
        MAX_REDIRECTS, USER_AGENT, TRAIN_START_DATE, TEST_START_DATE
    )

    # Reproducibility seed check
    assert SEED == 42, "SEED constant must equal 42"
    assert HTTP_TIMEOUT_SECONDS > 0.0, "HTTP timeout must be positive"
    assert MAX_REDIRECTS == 5, "MAX_REDIRECTS must be 5"
    assert "PhishResearchBot" in USER_AGENT, "USER_AGENT must specify research project"
    assert len(TRAIN_START_DATE) == 10 and len(TEST_START_DATE) == 10, "Split dates must be ISO 8601 strings"

    # Filesystem paths check
    assert BASE_DIR.exists(), f"BASE_DIR does not exist: {BASE_DIR}"
    assert DATA_DIR.exists(), f"DATA_DIR does not exist: {DATA_DIR}"
    assert RAW_DATA_DIR.exists(), f"RAW_DATA_DIR does not exist: {RAW_DATA_DIR}"
    assert CLEAN_DATA_DIR.exists(), f"CLEAN_DATA_DIR does not exist: {CLEAN_DATA_DIR}"
    assert FEATURES_DATA_DIR.exists(), f"FEATURES_DATA_DIR does not exist: {FEATURES_DATA_DIR}"
    assert MODELS_DIR.exists(), f"MODELS_DIR does not exist: {MODELS_DIR}"
    assert RESULTS_DIR.exists(), f"RESULTS_DIR does not exist: {RESULTS_DIR}"
    assert FIGURES_DIR.exists(), f"FIGURES_DIR does not exist: {FIGURES_DIR}"
    assert LOGS_DIR.exists(), f"LOGS_DIR does not exist: {LOGS_DIR}"


def test_experiment_logging(tmp_path: Path) -> None:
    """Verifies that log_experiment creates the ledger file with headers and appends rows."""
    from src.experiment_log import log_experiment

    test_csv = tmp_path / "test_experiments.csv"

    sample_params = {"n_estimators": 100, "max_depth": 6}
    sample_metrics = {"accuracy": 0.985, "precision": 0.982, "recall": 0.988, "f1": 0.985, "fpr": 0.012}

    # First write: File should be created with headers and 1 row
    log_experiment(
        model="StackingEnsemble_RF_XGB_LGBM",
        params=sample_params,
        seed=42,
        split="temporal_zero_day",
        metrics=sample_metrics,
        notes="Smoke test run",
        csv_path=test_csv,
    )

    assert test_csv.exists(), "test_experiments.csv was not created"

    with open(test_csv, mode="r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
        assert len(reader) == 2, f"Expected 2 lines (header + 1 record), found {len(reader)}"
        headers = reader[0]
        assert "timestamp_utc" in headers
        assert "model" in headers
        assert "accuracy" in headers

        row = reader[1]
        assert row[1] == "StackingEnsemble_RF_XGB_LGBM"
        assert row[3] == "42"
        assert row[4] == "temporal_zero_day"
        assert float(row[5]) == 0.985


if __name__ == "__main__":
    import tempfile
    print("[RUNNING] Smoke tests directly via python...")
    test_config_constants_and_paths()
    print("[PASS] Config constants and paths verified.")
    with tempfile.TemporaryDirectory() as temp_dir:
        test_experiment_logging(Path(temp_dir))
    print("[PASS] Experiment logging persistence verified.")
    try:
        test_core_library_imports()
        print("[PASS] All core libraries imported successfully.")
    except AssertionError as err:
        print(f"[INFO] Package imports status: {err}")
    print("[COMPLETED] Smoke test execution finished.")
