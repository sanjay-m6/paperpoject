# Phase 2: Literature Survey Guide & Research Questions (RQs)

## 1. Survey Scope and Search Protocol
To establish an authoritative foundation, survey **25 to 40 recent peer-reviewed publications (2021–2026)** across:
- **Databases:** IEEE Xplore, ScienceDirect (Elsevier), SpringerLink, ACM Digital Library, Google Scholar.
- **Search Keywords:**
  - `("phishing website detection" OR "phishing URL") AND ("machine learning" OR "ensemble" OR "stacking")`
  - `("phishing detection") AND ("explainable AI" OR "SHAP" OR "XAI")`
  - `("zero-day phishing" OR "concept drift") AND ("temporal split" OR "feature fusion")`

---

## 2. Categorization Taxonomy
Each reviewed paper must be mapped into one or more technical taxonomies:
1. **URL Lexical-based Approaches:** Pure static URL string analysis (character n-grams, entropy, token statistics).
2. **Content & DOM-based Approaches:** HTML parsing, CSS style analysis, external hyperlink ratios, form submission analysis.
3. **Host, DNS & Certificate Approaches:** WHOIS registration age, autonomous system numbers (ASN), DNS TXT/MX records, SSL/TLS certificate validity.
4. **Deep Learning Architectures:** Character-level CNNs, BiLSTM, Transformers (BERT, RoBERTa) on URL characters or DOM tokens.
5. **Ensemble & Hybrid Learning:** Bagging, Boosting (XGBoost, LightGBM, CatBoost), and Stacking architectures.
6. **Explainable AI (XAI) in Cyber Security:** LIME, SHAP, TreeSHAP for threat intelligence and transparency.

---

## 3. Formal Research Questions (RQ1 - RQ4)

### **RQ1: Multi-Source Feature Synergy**
> *To what extent does fusing URL lexical, host/WHOIS, SSL/TLS, and DOM content features improve classification F1-score and reduce False Positive Rates (FPR) compared to isolated single-source representations, especially when adversaries conceal lexical cues?*

### **RQ2: Stacked Heterogeneous Ensembles vs. Baselines**
> *Does a meta-learning stacked ensemble utilizing diverse tree-based base models (Random Forest, XGBoost, LightGBM) with out-of-fold validation achieve statistically significant performance gains over individual state-of-the-art baselines and deep learning models?*

### **RQ3: Resilience Against Zero-Day Phishing & Concept Drift**
> *How does the proposed framework withstand temporal concept drift when evaluated on chronological forward-testing splits (zero-day test sets) compared to traditional random k-fold cross-validation?*

### **RQ4: Interpretability and Forensics with Explainable AI**
> *How effectively can SHAP-based local and global interpretations isolate the most decisive evasive mechanisms across zero-day websites, and can this explanation guide feature pruning without degrading detection accuracy?*

---

## 4. Literature Survey Table Template (`survey_table.csv`)
Save notes and paper reviews into `research/literature/survey_table.csv` using the columns:

| Paper ID | Authors & Year | Venue / Index | Dataset Used | Modality / Features | Algorithms Evaluated | Best Result (Acc/F1/AUC) | Key Limitations Identified | Relevance to our Proposal |
|---|---|---|---|---|---|---|---|---|
| P01 | Example et al., 2023 | IEEE Trans. Inf. Forensics | PhishTank + Tranco (50k) | URL Lexical only | RF, XGBoost | Acc: 97.2%, F1: 0.96 | High FPR on URL shorteners; no content check | Supports RQ1 (need for host/content fusion) |
| P02 | Example et al., 2024 | Computers & Security | UCI + Custom (20k) | Content + DOM | CNN-LSTM | Acc: 96.5% | Extreme latency (5-10s per site); no temporal split | Supports RQ2 & RQ3 |
| P03 | Example et al., 2025 | IEEE Access | OpenPhish (80k) | URL + Host | Stacking + SHAP | F1: 0.978 | Blacklist bias; evaluated only on random split | Directly informs our stacking & XAI approach |

---

## 5. Identified Research Gaps
1. **Pervasive Random Split Bias:** Most existing papers claim 99%+ accuracy using random k-fold splits where identical or closely related domains leak between train and test folds. Performance collapses in real-world time-shifted evaluations.
2. **Latency vs. Security Trade-off:** Pure content-based models suffer high response latency or fail when pages block automated scrapers, while URL-only models are easily blinded by obfuscated links. Multi-source fusion with graceful fallback is under-researched.
3. **Lack of Actionable Explainability:** Existing models provide binary outputs (Phishing / Legitimate) without explaining why a site is flagged, hindering threat analysts during manual triage.
