# External Datasets Inventory & Evaluation Guide

**Project:** A Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection  
**Student:** Harikrishnan B (M.Tech CSE, Dr. M.G.R. Educational and Research Institute)  
**Standard:** Phase 13 External Generalization Benchmark

---

## 1. Candidate Dataset Inventory

| Dataset Identifier | Platform | Official URL | Total Samples | Class Balance (Legit / Phish) | Data Modality (Raw URLs vs Features) | Stated Labeling Source | License | Status & Verdict |
|:---|:---:|:---|:---:|:---:|:---:|:---|:---:|:---:|
| **`hf_pirocheto`** | Hugging Face | [pirocheto/phishing-url](https://huggingface.co/datasets/pirocheto/phishing-url) | **11,430** (7,658 Train / 3,772 Test) | Exactly **50.0% / 50.0%** (5,715 / 5,715) | **Both** (Raw URL string + 87 precomputed features) | Hannousse & Yahiouche benchmark (PhishTank, OpenPhish, Alexa/Tranco) | **CC-BY-4.0** | **Accepted** (Verified raw URLs + balanced + clear attribution) |
| **`uci_phiusiil`** | UCI ML Repository | [UCI ID 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+website) | **235,795** | 134,850 Legit / 100,945 Phish (~57% / 43%) | **Both** (Raw URL string + 54 precomputed features) | Arvind Prasad & Shalini Chandra (UNB / PhishTank, Alexa) | **CC-BY-4.0** | **Accepted** (Verified raw URLs + standard benchmark) |
| **`uci_phishing_327`** | UCI ML Repository | [UCI ID 327](https://archive.ics.uci.edu/dataset/327/phishing+websites) | **11,055** | 6,157 Legit / 4,898 Phish (44% / 56%) | **Features Only** (30 precomputed discrete {-1, 0, 1} attributes; **NO raw URLs**) | R. Mohammad, F. Thabtah, L. McCluskey (2015) | CC-BY-4.0 | **Rejected for Cross-Dataset Raw URL Track** (Lacks raw URL strings; cannot extract uniform `url_` features) |
| **`kaggle_web_page`** | Kaggle | [Web Page Phishing Detection](https://www.kaggle.com) | 11,430 | 50.0% / 50.0% | Both | Kaggle mirror of Hannousse & Yahiouche benchmark | CC-BY-4.0 | **Merged with `hf_pirocheto`** (Duplicate identical benchmark) |

---

## 2. In-Depth Candidate Profile & Verification Notes

### A. Hugging Face: `pirocheto/phishing-url`
- **Citation:** Hannousse, A., & Yahiouche, S. (2021). *"Towards benchmark datasets for machine learning based website phishing detection: An experimental study."* Engineering Applications of Artificial Intelligence, 104, 104347.
- **License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`).
- **Raw URL Availability:** Yes (`url` column present in train and test splits).
- **Label Encoding:** String values: `"legitimate"` and `"phishing"`.
- **Known Characteristics:** High-quality benchmark constructed from verified feeds. All rows include complete URL strings, allowing recomputation of identical `url_` lexical features without network dependencies.

### B. UCI Machine Learning Repository: `PhiUSIIL Phishing URL` (ID 967)
- **Citation:** Prasad, A., & Chandra, S. (2024). *"PhiUSIIL: A diverse and comprehensive dataset for phishing website detection using machine learning."* Computers & Security, 134, 103444.
- **License:** Creative Commons Attribution 4.0 International (`CC-BY-4.0`).
- **Raw URL Availability:** Yes (`URL` column present).
- **Label Encoding:** Integer `0` = Phishing, `1` = Legitimate (inverted relative to standard conventions; harmonizer remaps to `1 = Phishing, 0 = Legitimate`).
- **Known Characteristics:** Very large modern dataset (235k samples). Subsampled deterministically for benchmark parity.

### C. Reason for Rejecting Legacy Feature-Only Datasets
Datasets such as UCI ID 327 (11,055 samples) distribute pre-discretized categorical values (`-1, 0, 1`) calculated using subjective heuristic boundaries from 2015. Because the original raw URL strings were discarded, it is mathematically impossible to extract the framework's standardized lexical feature vector (`url_length`, `url_host_entropy`, `url_count_digits`). To maintain scientific consistency, cross-dataset generalization requires identical feature extraction pipelines across all participating datasets.
