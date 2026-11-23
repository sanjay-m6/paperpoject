"""
Configuration module for Phishing Website Detection Framework.

Centralizes filesystem paths, reproducibility seeds, networking rules,
and temporal split partition dates.
"""

from pathlib import Path
from typing import Dict, Any

# Root Project Directories
BASE_DIR: Path = Path(__file__).resolve().parent.parent

# Data Directories
DATA_DIR: Path = BASE_DIR / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
CLEAN_DATA_DIR: Path = DATA_DIR / "clean"
FEATURES_DATA_DIR: Path = DATA_DIR / "features"

# Artifact & Results Directories
MODELS_DIR: Path = BASE_DIR / "models"
RESULTS_DIR: Path = BASE_DIR / "results"
FIGURES_DIR: Path = RESULTS_DIR / "figures"
LOGS_DIR: Path = RESULTS_DIR / "logs"
DOCS_DIR: Path = BASE_DIR / "docs"
PAPER_DIR: Path = BASE_DIR / "paper"
RESEARCH_DIR: Path = BASE_DIR / "research"
APP_DIR: Path = BASE_DIR / "app"
TESTS_DIR: Path = BASE_DIR / "tests"

# Experiment & Ledger Paths
EXPERIMENTS_CSV: Path = RESULTS_DIR / "experiments.csv"

# Global Random State for Reproducibility
SEED: int = 42

# Network & Ingestion Constraints
HTTP_TIMEOUT_SECONDS: float = 5.0
MAX_REDIRECTS: int = 5
MAX_RESPONSE_SIZE_BYTES: int = 5 * 1024 * 1024  # 5 MB maximum response buffer

# Research Identification User-Agent
USER_AGENT: str = (
    "PhishResearchBot/1.0 "
    "(+https://github.com/academic-research/phishing-detection; "
    "M.Tech-Academic-Study; contact: harikrishnan@mgreri.ac.in)"
)

# Temporal Split Partition Date Placeholders (ISO 8601 YYYY-MM-DD)
TRAIN_START_DATE: str = "2026-01-01"
TRAIN_END_DATE: str = "2026-06-30"
TEST_START_DATE: str = "2026-07-01"   # Strictly chronological future (Zero-Day test set)
TEST_END_DATE: str = "2026-09-30"

# Feature Group Descriptors
FEATURE_MODALITIES: Dict[str, str] = {
    "lexical": "URL Lexical & Syntactic Attributes",
    "host": "Domain, WHOIS & DNS Records",
    "ssl": "SSL/TLS Certificate Validity & Authority",
    "content": "HTML DOM & JavaScript Structural Cues",
}

# Feature Extraction Caching & Constraints
FEATURES_CACHE_DIR: Path = FEATURES_DATA_DIR / "cache"
FETCH_TIMEOUT_SECONDS: float = 10.0

# Suspicious TLDs observed frequently in malicious and disposable campaigns
SUSPICIOUS_TLDS = {
    "xyz", "top", "work", "loan", "click", "fit", "gq", "cf", "tk", "ml", "ga",
    "buzz", "country", "stream", "live", "club", "info", "monster", "rest", "cam"
}

# Known URL Shortener Domains
URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "adf.ly", "bit.do", "cutt.ly", "shorturl.at", "rebrand.ly", "tiny.cc"
}

# Suspicious Brand / Credential Harvesting Tokens
SUSPICIOUS_TOKENS = [
    "login", "secure", "verify", "account", "update", "bank", "signin",
    "wallet", "confirm", "support", "service", "banking", "authenticate",
    "validate", "recovery", "security", "webscr", "cmd"
]

# Phase 6: Preprocessing, Splits & Selection Settings
RARE_CATEGORY_MIN_FREQ: int = 10
CORRELATION_THRESHOLD: float = 0.95
EXCLUDE_LEAKAGE_FEATURES: bool = True
LEAKAGE_FEATURES = ["fetch_failed", "fail_reason", "extraction_time_ms"]

SPLITS_JSON: Path = FEATURES_DATA_DIR / "splits.json"
SELECTED_FEATURES_JSON: Path = FEATURES_DATA_DIR / "selected_features.json"
FEATURE_SELECTION_CSV: Path = RESULTS_DIR / "feature_selection.csv"
FEATURE_SELECTION_MD: Path = RESULTS_DIR / "feature_selection.md"
TEMPORAL_CUTOFF_DATE: str = "2026-06-30"

# Phase 7: Baseline Modeling Settings
DEFAULT_SEEDS = [42, 43, 44, 45, 46]
PREDICTIONS_DIR: Path = RESULTS_DIR / "predictions"
BASELINES_CSV: Path = RESULTS_DIR / "baselines.csv"
BASELINES_MD: Path = RESULTS_DIR / "baselines.md"
BASELINE_NOTES_MD: Path = RESULTS_DIR / "baseline_notes.md"

# Phase 8: Proposed Stacking Model & Tuning Settings
OPTUNA_DIR: Path = RESULTS_DIR / "optuna"
BEST_PARAMS_JSON: Path = RESULTS_DIR / "best_params.json"
BASELINES_TUNED_CSV: Path = RESULTS_DIR / "baselines_tuned.csv"
THRESHOLD_MD: Path = RESULTS_DIR / "threshold.md"
PROPOSED_MODEL_MD: Path = RESULTS_DIR / "proposed_model.md"
PROPOSED_ABLATION_CSV: Path = RESULTS_DIR / "proposed_ablation.csv"
PROPOSED_ABLATION_MD: Path = RESULTS_DIR / "proposed_ablation.md"
STACKING_MODEL_JOBLIB: Path = MODELS_DIR / "stacking_model.joblib"
STACKING_MODEL_META_JSON: Path = MODELS_DIR / "stacking_model_meta.json"
SEARCH_SPACE_MD: Path = DOCS_DIR / "search_space.md"
CALIBRATION_CURVE_PNG: Path = FIGURES_DIR / "calibration_curve.png"

# Phase 9: Full Evaluation, Significance & Robustness Settings
FINAL_COMPARISON_CSV: Path = RESULTS_DIR / "final_comparison.csv"
FINAL_COMPARISON_MD: Path = RESULTS_DIR / "final_comparison.md"
ABLATION_FEATURES_CSV: Path = RESULTS_DIR / "ablation_features.csv"
ABLATION_FEATURES_MD: Path = RESULTS_DIR / "ablation_features.md"
SIGNIFICANCE_MD: Path = RESULTS_DIR / "significance.md"
TEMPORAL_ANALYSIS_MD: Path = RESULTS_DIR / "temporal_analysis.md"
ERROR_ANALYSIS_CSV: Path = RESULTS_DIR / "error_analysis.csv"
ERROR_ANALYSIS_MD: Path = RESULTS_DIR / "error_analysis.md"
ROBUSTNESS_MD: Path = RESULTS_DIR / "robustness.md"
EFFICIENCY_MD: Path = RESULTS_DIR / "efficiency.md"
RESULTS_SUMMARY_MD: Path = RESULTS_DIR / "results_summary.md"

# Phase 9 Figure Paths (300 DPI)
FIGURE_ABLATION_PNG: Path = FIGURES_DIR / "ablation_features.png"
FIGURE_TEMPORAL_DRIFT_PNG: Path = FIGURES_DIR / "temporal_drift.png"
FIGURE_CONFUSION_MATRICES_PNG: Path = FIGURES_DIR / "confusion_matrices.png"
FIGURE_ROC_CURVES_PNG: Path = FIGURES_DIR / "roc_curves.png"
FIGURE_PR_CURVES_PNG: Path = FIGURES_DIR / "pr_curves.png"
FIGURE_CALIBRATION_RELIABILITY_PNG: Path = FIGURES_DIR / "calibration_reliability.png"
FIGURE_MODEL_COMPARISON_PNG: Path = FIGURES_DIR / "model_comparison_errorbars.png"

N_OPTUNA_TRIALS: int = 20
DEFAULT_CALIBRATION_METHOD: str = "sigmoid"  # Platt scaling
DEFAULT_TARGET_RECALL: float = 0.95

# Model Default Hyperparameters (Un-tuned Baselines)
DT_PARAMS = {
    "max_depth": 10,
    "min_samples_split": 5,
    "class_weight": "balanced",
}

LR_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "class_weight": "balanced",
    "solver": "lbfgs",
}

RF_PARAMS = {
    "n_estimators": 100,
    "max_depth": 15,
    "min_samples_split": 5,
    "class_weight": "balanced",
}

XGB_PARAMS = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "eval_metric": "logloss",
}

LGBM_PARAMS = {
    "n_estimators": 100,
    "max_depth": 6,
    "learning_rate": 0.1,
    "verbose": -1,
}

# Deep Baseline Architecture Hyperparameters (Character-level CNN)
MAX_URL_CHAR_LEN: int = 200
CNN_EMBEDDING_DIM: int = 32
CNN_NUM_FILTERS: int = 64
CNN_KERNEL_SIZES = [3, 5, 7]
CNN_DROPOUT: float = 0.3
CNN_LEARNING_RATE: float = 0.001
CNN_BATCH_SIZE: int = 16
CNN_MAX_EPOCHS: int = 30
CNN_EARLY_STOPPING_PATIENCE: int = 5

# Phase 10: Explainability & SHAP Configuration
SHAP_DIR: Path = RESULTS_DIR / "shap"
SHAP_TOP_FEATURES_CSV: Path = RESULTS_DIR / "shap_top_features.csv"
FIGURE_SHAP_BEESWARM_PNG: Path = FIGURES_DIR / "shap_beeswarm.png"
FIGURE_SHAP_BAR_PNG: Path = FIGURES_DIR / "shap_bar.png"
FIGURE_SHAP_GROUP_CONTRIBUTION_PNG: Path = FIGURES_DIR / "shap_group_contribution.png"
EXPLAINABILITY_MD: Path = RESULTS_DIR / "explainability.md"
SHAP_BACKGROUND_SAMPLES: int = 50
SHAP_EXPLAIN_SAMPLES: int = 100
SHAP_STABILITY_SEEDS = [42, 43, 44]

# External Datasets Configuration
EXTERNAL_DATA_DIR: Path = DATA_DIR / "external"
EXTERNAL_RAW_DIR: Path = EXTERNAL_DATA_DIR / "raw"
EXTERNAL_PROCESSED_DIR: Path = EXTERNAL_DATA_DIR / "processed"
EXTERNAL_COMPARISON_CSV: Path = RESULTS_DIR / "external_comparison.csv"
EXTERNAL_COMPARISON_MD: Path = RESULTS_DIR / "external_comparison.md"
EXTERNAL_SUMMARY_MD: Path = RESULTS_DIR / "external_summary.md"
LABEL_MAPPING_MD: Path = DOCS_DIR / "label_mapping.md"
FEATURE_TRACKS_MD: Path = DOCS_DIR / "feature_tracks.md"
EXTERNAL_DATASETS_MD: Path = DOCS_DIR / "external_datasets.md"
CROSS_DATASET_OVERLAP_CSV: Path = RESULTS_DIR / "cross_dataset_overlap.csv"
LABEL_CONFLICTS_CSV: Path = RESULTS_DIR / "label_conflicts.csv"
FIGURE_CROSS_DATASET_HEATMAP_PNG: Path = FIGURES_DIR / "cross_dataset_heatmap.png"
FIGURE_LEARNING_CURVE_PNG: Path = FIGURES_DIR / "external_learning_curve.png"
FIGURE_SOURCE_FINGERPRINT_PNG: Path = FIGURES_DIR / "source_fingerprint.png"


