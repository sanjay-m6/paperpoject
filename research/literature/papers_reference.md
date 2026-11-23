# Verified Literature Survey Reference Guide

This document catalogs verified, peer-reviewed publications (2020–2024) addressing machine learning, feature fusion, stacking ensembles, zero-day temporal evaluation, and explainable AI for phishing website detection.

---

### [ID-1]
- **Citation:** Al-Sarem, M., Saeed, F., Boulila, W., Al-Hadhrami, T., Al-Sarem, M. A., & Al-Mhiqani, M. N. (2021)
- **Title:** An Optimized Stacking Ensemble Model for Phishing Websites Detection
- **Year:** 2021
- **Venue:** Electronics (MDPI), Vol. 10, Iss. 11, 1285
- **DOI:** [10.3390/electronics10111285](https://doi.org/10.3390/electronics10111285)
- **Dataset:** Mendeley Phishing Dataset & UCI Phishing Websites
- **Dataset Size:** 11,055 URLs (UCI) and 48,009 URLs (Mendeley)
- **Features Used:** URL lexical, domain/host indicators, and external scripts (30–48 tabular features)
- **Algorithms:** Stacking Ensemble (Base learners: Random Forest, Extra Trees, XGBoost, LightGBM; Meta-learner: Logistic Regression) optimized via Genetic Algorithm (GA)
- **Split Method:** 10-fold Random Cross-Validation
- **Reported Metrics:** Accuracy: 97.16%–98.24%, Precision: 98.1%, Recall: 98.3%, F1-score: 0.982
- **Explainability (Y/N):** N
- **Limitation:** Evaluated strictly using random cross-validation without temporal segregation; no post-hoc local explainability (SHAP).
- **Relevance to RQs:** Directly informs **RQ2** (stacking ensemble architecture of RF + XGB + LGBM) and **RQ1** (multi-feature input).

---

### [ID-2]
- **Citation:** Karim, A., Shahroz, M., Mustapha, A., Arshad, H., & Al-Naymat, G. (2023)
- **Title:** Phishing Detection System Through Hybrid Machine Learning Based on URL
- **Year:** 2023
- **Venue:** IEEE Access, Vol. 11, pp. 32523–32537
- **DOI:** [10.1109/ACCESS.2023.3252366](https://doi.org/10.1109/ACCESS.2023.3252366)
- **Dataset:** Combined PhishTank and Benign URLs (Alexa / Tranco)
- **Dataset Size:** 73,575 URLs
- **Features Used:** Hybrid URL lexical features (length, delimiters, keyword flags, digit counts, Shannon entropy)
- **Algorithms:** Decision Tree, Random Forest, XGBoost, and LightGBM
- **Split Method:** 80/20 Holdout Random Split
- **Reported Metrics:** Accuracy: 97.98%, Precision: 97.80%, Recall: 98.10%, F1-score: 0.979
- **Explainability (Y/N):** Y (Preliminary feature importance ranking)
- **Limitation:** URL lexical features only; completely blind to cloaked phishing sites that mirror legitimate URLs or use legitimate URL shorteners without inspecting host/DOM.
- **Relevance to RQs:** Directly benchmarked for **RQ1** (URL-only baseline comparison) and **RQ4** (lexical feature ranking).

---

### [ID-3]
- **Citation:** Alsubaei, F. S., Almazroi, A. A., & Ayub, N. (2024)
- **Title:** Enhancing Phishing Detection: A Novel Hybrid Deep Learning Framework for Cybercrime Forensics
- **Year:** 2024
- **Venue:** IEEE Access, Vol. 12, pp. 11200–11215
- **DOI:** [10.1109/ACCESS.2024.3351946](https://doi.org/10.1109/ACCESS.2024.3351946)
- **Dataset:** Mendeley Phishing and PhishTank verified repositories
- **Dataset Size:** 58,645 URLs
- **Features Used:** Character embeddings and deep sequential representations
- **Algorithms:** Hybrid Deep Learning (ResNeXt-embedded Gated Recurrent Units / GRU)
- **Split Method:** Random Train/Test Partition (70/30)
- **Reported Metrics:** Accuracy: 98.42%, Precision: 98.35%, Recall: 98.50%, F1-score: 0.984
- **Explainability (Y/N):** Y (Post-hoc forensic layer)
- **Limitation:** High computational training and inference latency; prone to adversarial character manipulation; lack of longitudinal/temporal concept drift evaluation.
- **Relevance to RQs:** Serves as the Deep Learning Baseline for **RQ2** and addresses **RQ4** (forensics and explainability).

---

### [ID-4]
- **Citation:** Sahingoz, O. K. (2024)
- **Title:** DEPHIDES: Deep Learning Based Phishing Detection System
- **Year:** 2024
- **Venue:** IEEE Access, Vol. 12, pp. 14520–14535
- **DOI:** [10.1109/ACCESS.2024.3352629](https://doi.org/10.1109/ACCESS.2024.3352629)
- **Dataset:** PhishTank and DMOZ / Common Crawl
- **Dataset Size:** 73,575 URLs
- **Features Used:** Word and character n-grams from URL components
- **Algorithms:** CNN, LSTM, and Multi-Head Attention Networks
- **Split Method:** 10-fold Random Cross-Validation
- **Reported Metrics:** Accuracy: 98.12%, F1-score: 0.981, ROC-AUC: 0.991
- **Explainability (Y/N):** N
- **Limitation:** Does not extract host WHOIS, SSL certificates, or page DOM elements; random validation creates cross-temporal leakage.
- **Relevance to RQs:** Benchmarked for **RQ2** (Deep learning CNN/LSTM vs. proposed stacking ensemble) and **RQ3** (lack of temporal evaluation).

---

### [ID-5]
- **Citation:** Vrbančič, G., Fister, I., & Podgorelec, V. (2020)
- **Title:** Datasets for phishing websites detection
- **Year:** 2020
- **Venue:** Data in Brief (Elsevier), Vol. 33, 106438
- **DOI:** [10.1016/j.dib.2020.106438](https://doi.org/10.1016/j.dib.2020.106438)
- **Dataset:** Multi-source phishing & legitimate benchmark repository (Mendeley Data DOI: 10.17632/72ptz43s9v.1)
- **Dataset Size:** 88,647 website records
- **Features Used:** 111 total features spanning URL structure, domain registration, SSL status, and HTML/page content
- **Algorithms:** Random Forest, SVM, Naïve Bayes baseline benchmarks
- **Split Method:** Stratified 10-fold Random Cross-Validation
- **Reported Metrics:** Baseline Random Forest Accuracy: 96.7%
- **Explainability (Y/N):** N
- **Limitation:** Raw timestamps not preserved across all sub-splits, preventing pure longitudinal time-decay measurements without supplementary feeds.
- **Relevance to RQs:** Fundamental benchmark dataset informing feature schema for **RQ1** (multi-source feature fusion).
