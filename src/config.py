"""
Configuration module for Phishing Website Detection Framework.
Centralizes paths, parameters, seeds, and network timeouts.
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CLEAN_DATA_DIR = DATA_DIR / "clean"
FEATURES_DATA_DIR = DATA_DIR / "features"

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
DOCS_DIR = BASE_DIR / "docs"
PAPER_DIR = BASE_DIR / "paper"
APP_DIR = BASE_DIR / "app"

# Reproducibility
RANDOM_SEED = 42
CV_FOLDS = 5

# Network & Extraction Timeouts
HTTP_TIMEOUT_SECONDS = 5
DNS_TIMEOUT_SECONDS = 3
WHOIS_TIMEOUT_SECONDS = 5
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

# Feature Group Names
FEATURE_GROUPS = {
    "lexical": "URL Lexical Characteristics",
    "host": "Domain, DNS & WHOIS Metadata",
    "ssl": "SSL/TLS Certificate Security",
    "content": "HTML & JavaScript Structural DOM Cues"
}
