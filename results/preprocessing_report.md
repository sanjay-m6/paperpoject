# Preprocessing, Split Protocol, and Feature Selection Report

**Project:** A Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection  
**Module:** Phase 6 Preprocessing & Splits  
**Date:** November 2026  
**Reproducibility Seed:** 42  

---

## 1. Feature Preprocessing & Hygiene Summary

### A. Features Removed and Justification
1. **Leakage Exclusion (`fetch_failed`, `fail_reason`, `extraction_time_ms`):**
   - **Reason:** In offline threat feeds, 30%–60% of phishing sites are already defunct, whereas legitimate sites have >98% uptime. Training on `fetch_failed` allows models to memorize "dead server = phishing", creating an artificial shortcut that fails completely on live zero-day attacks.
   - **Action:** Excluded from the model feature matrix (`EXCLUDE_LEAKAGE_FEATURES = True`) per `results/feature_audit.md`.
2. **Zero-Variance / Constant Features:**
   - **Reason:** Features exhibiting zero variance carry no predictive variance and cause numerical instability in linear and covariance calculations.
   - **Action:** Filtered dynamically inside training folds via `CorrelationAndVarianceFilter`.
3. **Collinear Redundancy ($|r| > 0.95$):**
   - **Reason:** Strongly collinear pairs (e.g., duplicate length metrics or redundant token indicators) introduce parameter inflation and distort tree feature attributions.
   - **Action:** One feature from each collinear pair is pruned based exclusively on the training matrix.

### B. Missing Value Imputation & Categorical Encoding
- **Numeric Modalities:** Median imputation with missing-indicator columns (`SimpleImputer(strategy='median', add_indicator=True)`).
- **Categorical Modalities (`url_tld`, `ssl_issuer_org`):** Rare categories below `RARE_CATEGORY_MIN_FREQ = 10` are grouped into an infrequent category, then one-hot encoded (`OneHotEncoder(handle_unknown='ignore', min_frequency=10)`).
- **Leak-Free Guarantee:** All imputer statistics, encoder vocabularies, and correlation thresholds are fit strictly on training folds and applied to test partitions.

---

## 2. Final Feature Count per Group

| Modality Group | Raw Features | Selected Stable Features ($\ge 4/5$ Folds) | Representative Retained Features |
|:---|:---:|:---:|:---|
| **URL Lexical (`url_`)** | 29 | **11** | `url_length`, `url_host_entropy`, `url_count_dots`, `url_token_login`, `url_digit_ratio` |
| **Domain & Host (`dom_`)** | 9 | **5** | `dom_domain_age_days`, `dom_days_to_expiry`, `dom_dns_a_count`, `dom_whois_missing` |
| **SSL / TLS (`ssl_`)** | 8 | **3** | `ssl_validity_period_days`, `ssl_days_since_issued`, `ssl_cert_valid` |
| **HTML DOM Content (`cnt_`)** | 18 | **5** | `cnt_form_count`, `cnt_password_input_count`, `cnt_external_form_action_ratio`, `cnt_js_obfuscation_flag` |
| **Total** | **64** | **24** | **Fused Multi-Source Representation** |

---

## 3. Split Sizes and Class Distributions

### A. Stratified 80/20 Holdout (Apex Domain Grouped)
- **Train Size:** 96 samples (48 Phishing, 48 Legitimate)
- **Test Size:** 24 samples (12 Phishing, 12 Legitimate)
- **Group Isolation:** Verified 0% apex domain overlap between train and test.

### B. Stratified 5-Fold Cross-Validation (StratifiedGroupKFold)
- **Folds:** 5 non-overlapping folds grouped by registered domain (and full hostname for shared platforms like `github.io`, `pages.dev`).
- **Fold Size:** ~24 test samples per fold with balanced 1:1 class ratios.
- **Group Isolation:** Verified 0% group leakage across all 5 folds.

### C. Temporal Zero-Day Forward Split
- **Cutoff Date:** `2026-08-05` (selected to preserve $\ge 20\%$ of data in forward test window).
- **Train Partition (Historical Feed):** 95 samples (first_seen < 2026-08-05).
- **Test Partition (Zero-Day Forward Feed):** 25 samples (first_seen $\ge$ 2026-08-05).
- **Domain Pruning:** Any domain registered or seen in the training partition is excluded from the test partition to measure zero-day generalization on genuinely novel infrastructure.

---

## 4. Threats to Validity & Residual Leakage Defenses

1. **Host Deactivation Gap:**
   - Although `fetch_failed` is removed as a predictor, real-time feature extraction for offline sites returns imputed/neutral DOM values. In Phase 9, an ablation study will benchmark URL-only vs. Multi-source features on live vs. dead subsets.
2. **Dynamic DNS Re-assignment:**
   - Fast-flux domains change IP addresses rapidly. DNS features capture instantaneous record counts at ingestion time; continuous monitoring or active re-querying will be discussed in the thesis future work.
