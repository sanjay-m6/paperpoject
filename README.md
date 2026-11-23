# A Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection

**Student:** Harikrishnan B (M.Tech CSE, Dr. M.G.R. Educational and Research Institute, Chennai)  
**Academic Year:** 2026-2027  

---

## 1. Project Goal
The objective of this dissertation is to build an end-to-end machine learning system that classifies website URLs as **Legitimate** or **Phishing** with a calibrated confidence score. The framework:
- Fuses multi-source features across **URL lexical**, **domain/WHOIS/DNS**, **SSL/TLS certificates**, and **HTML/JavaScript DOM** markers.
- Deploys a heterogeneous **stacking ensemble** combining **Random Forest**, **XGBoost**, and **LightGBM** base learners coordinated by a **Logistic Regression** meta-classifier.
- Evaluates real-world **zero-day generalization** through chronological **temporal-split** validation to address concept drift.
- Unpacks classification decisions using **SHAP (SHapley Additive exPlanations)** for global feature ranking and local instance attribution.

---

## 2. Safety & Operational Precaution
> **CRITICAL SECURITY NOTE:**
> Live phishing websites host active malware, credential harvesters, and exploit kits.
> - **Always fetch and inspect suspicious URLs inside an isolated virtual machine (VM) or sandboxed container.**
> - **Never navigate to live phishing links using your daily workstation or logged-in browser profiles.**
> - Take a clean VM snapshot prior to running high-throughput web scraping or DOM collection scripts.

---

## 3. Repository Structure

```
project/
├── data/
│   ├── raw/               # Downloaded raw feeds (PhishTank, OpenPhish, Tranco)
│   ├── clean/             # Cleaned, deduplicated, timestamped dataset
│   └── features/          # Extracted multi-source feature matrices
├── src/
│   ├── __init__.py
│   ├── config.py          # Central paths, SEED = 42, timeouts, split date constants
│   ├── logger.py          # Rotating file and console logger
│   ├── experiment_log.py  # Structured tracking to results/experiments.csv
│   └── features/          # Modular feature extraction extractors
├── notebooks/             # Exploratory analysis and prototyping
├── models/                # Serialized trained model weights and meta-learners
├── results/
│   ├── figures/           # ROC curves, PR curves, SHAP summary/waterfall plots
│   ├── logs/              # Rotating application and training execution logs
│   └── experiments.csv    # Benchmark metric tracking ledger
├── app/                   # Streamlit live URL classification web dashboard
├── docs/
│   └── approval/          # Title approval forms and write-ups
├── paper/                 # IEEE conference / journal publication draft
├── research/
│   └── literature/        # Survey tables and verified paper dossiers
└── tests/                 # Test suite (smoke tests, unit tests, pipeline tests)
```

---

## 4. Setup Steps

### Prerequisites
- Python 3.11+
- Git

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd project

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Upgrade pip and install pinned dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# Run smoke test suite
pytest tests/test_smoke.py -v
```

---

## 5. How to Run Each Phase

- **Phase 1 (Title Approval):** Review [docs/approval/title_writeup.md](docs/approval/title_writeup.md).
- **Phase 2 (Literature Survey):** Inspect [research/literature/survey_template.csv](research/literature/survey_template.csv) and [research/literature/papers_reference.md](research/literature/papers_reference.md).
- **Phase 3 (Environment Setup):** Execute `pytest tests/test_smoke.py` to confirm paths, config, and logging.
- **Phase 4 (Dataset Collection):** Execute data ingestion scripts in `src/data/` (PhishTank, OpenPhish, Tranco).
- **Phase 5 (Feature Engineering):** Run feature extractors in `src/features/` to generate `data/features/features.csv`.
- **Phase 6 (Preprocessing & Splits):** Apply temporal train/test partitioning and feature pruning.
- **Phase 7 (Baseline Modeling):** Train standalone baseline models (URL-only, RF, XGB, LGBM, DL).
- **Phase 8 (Proposed Model):** Train stacking ensemble with out-of-fold calibration and Optuna HPO.
- **Phase 9 (Evaluation):** Compute metrics, temporal zero-day drift, and McNemar significance tests.
- **Phase 10 (Explainability):** Generate TreeSHAP summary and instance-level force plots into `results/figures/`.
- **Phase 11 (Web App Demo):** Launch `streamlit run app/app.py` for interactive live scanning.
- **Phase 12 (Paper Writing):** Compile findings into IEEE manuscript in `paper/`.

---

## 6. License Placeholder
This research project is licensed under the MIT License - see the `LICENSE` file for details.
