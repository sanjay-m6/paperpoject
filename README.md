# Hybrid Multi-Source Feature Fusion & Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Framework: Scikit-Learn | LightGBM | XGBoost | SHAP](https://img.shields.io/badge/ML-Stacking%20Ensemble-orange.svg)]()

> **M.Tech Dissertation Project (24-Week Roadmap)**  
> **Domain:** Cyber Security & Applied Machine Learning  
> **Key Focus:** Zero-Day Generalization, Multi-Source Feature Fusion, Stacked Ensembling, and Explainable AI (SHAP)

---

## 1. Project Overview

Phishing attacks have rapidly evolved into sophisticated, evasive threats that easily circumvent traditional blacklists and static rule-based filters. Modern attackers exploit short-lived domain registrations, HTTPS certificates, free cloud hosting, and dynamic client-side rendering.

This project proposes an end-to-end detection framework that:
1. **Fuses multi-source features**:
   - **URL Lexical:** Statistical lengths, special token ratios, structural entropy, subdomains.
   - **Host & DNS/WHOIS:** Domain age, registration validity period, registrar reputability, DNS record counts.
   - **SSL/TLS Security:** Certificate issuer authority, validity span, SAN counts.
   - **HTML & JavaScript DOM Content:** Form action targets, external resource ratios, hidden iframes, DOM obfuscation.
2. **Deploys a Stacked Ensemble Architecture**:
   - Diverse base classifiers (**Random Forest**, **XGBoost**, **LightGBM**) evaluated via out-of-fold cross-validation.
   - Meta-learner (**Logistic Regression**) for calibrated, non-linear consensus decision making.
3. **Validates Zero-Day Robustness**:
   - Evaluated under rigorous **temporal splitting** (training on historical feeds, testing on strictly future zero-day attacks) to prevent look-ahead bias and mimic real-world deployment.
4. **Delivers Transparent Explainability (XAI)**:
   - Global feature importance and local instance-level explanations using **SHAP (SHapley Additive exPlanations)**.
5. **Interactive Web Application**:
   - Live inference dashboard built with **Streamlit / Flask** providing prediction confidence, risk breakdown, and SHAP-driven visual feature attributions.

---

## 2. Repository Structure

```
project/
├── data/
│   ├── raw/               # Downloaded raw feeds (PhishTank, OpenPhish, Tranco)
│   ├── clean/             # Deduplicated, verified, timestamped datasets
│   └── features/          # Extracted multi-source feature matrices (CSV/Parquet)
├── src/
│   ├── __init__.py
│   ├── config.py          # Central paths, random seeds, timeout configurations
│   ├── features.py        # Modular feature extractors (URL, WHOIS, SSL, Content)
│   ├── train.py           # Training pipelines & stacked ensemble definition
│   ├── evaluate.py        # Evaluation metrics, temporal split, ablation studies
│   ├── explainability.py  # SHAP summary, dependence, and waterfall/force plots
│   └── utils.py           # Logging, timing, and metric serialization helpers
├── notebooks/             # Exploratory Data Analysis & experimentation notebooks
├── models/                # Serialized trained models & metadata (.pkl / .joblib)
├── results/               # Metric logs, figures (ROC, PR curves), ablation tables
├── app/                   # Web demonstration application (Streamlit / Flask)
├── docs/                  # Academic documentation & progress reports
│   └── approval/          # Title submission form & one-page write-up
├── research/
│   └── literature/        # Literature survey table, paper notes, research questions
└── paper/                 # IEEE conference / journal publication draft & LaTeX assets
```

---

## 3. Research Questions

- **RQ1 (Multi-Source Feature Fusion):** How significantly does fusing host, SSL, and content features improve detection over URL-only representations under high adversarial camouflage?
- **RQ2 (Stacked Ensembling):** Does meta-learning with out-of-fold stacked base estimators outperform individual state-of-the-art tree ensembles and deep baselines across precision, recall, and false positive rates (FPR)?
- **RQ3 (Zero-Day Generalization):** How resilient is the trained framework against concept drift when evaluated on temporally segregated, emerging phishing campaigns?
- **RQ4 (Explainability & Auditing):** Can instance-level SHAP attributions distinguish genuine phishing signals from non-malicious anomalies to assist security operations center (SOC) analysts?

---

## 4. Setup & Installation

### Prerequisites
- Python 3.10+ (Tested on Python 3.13)
- Git

### Installation
```bash
# Clone the repository
git clone <repo-url>
cd project

# Create and activate virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 5. 24-Week Phase Tracker

| Phase | Description | Status |
|:---|:---|:---:|
| **Phase 1** | Title Approval and Planning | 🟡 In Progress |
| **Phase 2** | Literature Survey and Gap Analysis (25-40 papers) | 🟡 In Progress |
| **Phase 3** | Environment and Repository Setup | 🟢 Complete |
| **Phase 4** | Dataset Collection and Cleaning (PhishTank, OpenPhish, Tranco) | ⚪ Upcoming |
| **Phase 5** | Feature Engineering (Multi-Source Extractor Pipeline) | ⚪ Upcoming |
| **Phase 6** | Preprocessing, Feature Selection & Leak-Free Splitting | ⚪ Upcoming |
| **Phase 7** | Baseline Modeling (URL-only, RF, XGB, LGBM, Deep Learning) | ⚪ Upcoming |
| **Phase 8** | Proposed Model (Stacked Ensemble + Optuna HPO) | ⚪ Upcoming |
| **Phase 9** | Evaluation, Temporal Testing, Ablation & Significance Tests | ⚪ Upcoming |
| **Phase 10** | Explainability (SHAP Global & Local Interpretability) | ⚪ Upcoming |
| **Phase 11** | Interactive Application Development (Streamlit / Flask Demo) | ⚪ Upcoming |
| **Phase 12** | Research Paper Writing (IEEE Format) | ⚪ Parallel |
| **Phase 13** | Paper Submission (Scopus Conference / Journal) | ⚪ Upcoming |
| **Phase 14** | Thesis Preparation, Final PPT & Viva Voce | ⚪ Upcoming |

---

## 6. License
This project is developed for M.Tech academic research and is distributed under the MIT License.
