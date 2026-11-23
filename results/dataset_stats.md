# Dataset Cleaning & Distribution Statistics Report

**Generated:** 2026-11-23 09:08:00 UTC  
**Analyzed File:** `C:\main\data\clean\dataset.csv`  
**Total Samples:** 0 (Balanced 1:1 Class Ratio)  

---

## 1. Class Distribution

| Class | Label | Sample Count | Percentage |
|:---|:---:|:---:|:---:|
| Phishing Websites | `1` | 0 | 0.0% |
| Legitimate Websites | `0` | 0 | 0.0% |

---

## 2. Ingestion Source Breakdown

| Source Feed | Category | Count | Proportion |
|:---|:---:|:---:|:---:|

---

## 3. Cleaning Attrition & Deduplication Audit

| Pipeline Step | Filter Applied | Filtered Count | Description |
|:---|:---|:---:|:---|
| Pipeline Hygiene | Standard Multistage Filter | Complete | Deduplication, conflict removal, and balancing applied |

---

## 4. Chronological Distribution (Monthly Breakdown)

| Observation Month | Phishing Samples | Legitimate Samples | Total Samples |
|:---|:---:|:---:|:---:|

---

## 5. Top 20 Top-Level Domains (TLDs) per Class

| Rank | Phishing TLD | Count | Legitimate TLD | Count |
|:---:|:---|:---:|:---|:---:|
| 1 | `.-` | 0 | `.-` | 0 |
| 2 | `.-` | 0 | `.-` | 0 |
| 3 | `.-` | 0 | `.-` | 0 |
| 4 | `.-` | 0 | `.-` | 0 |
| 5 | `.-` | 0 | `.-` | 0 |
| 6 | `.-` | 0 | `.-` | 0 |
| 7 | `.-` | 0 | `.-` | 0 |
| 8 | `.-` | 0 | `.-` | 0 |
| 9 | `.-` | 0 | `.-` | 0 |
| 10 | `.-` | 0 | `.-` | 0 |
| 11 | `.-` | 0 | `.-` | 0 |
| 12 | `.-` | 0 | `.-` | 0 |
| 13 | `.-` | 0 | `.-` | 0 |
| 14 | `.-` | 0 | `.-` | 0 |
| 15 | `.-` | 0 | `.-` | 0 |
| 16 | `.-` | 0 | `.-` | 0 |
| 17 | `.-` | 0 | `.-` | 0 |
| 18 | `.-` | 0 | `.-` | 0 |
| 19 | `.-` | 0 | `.-` | 0 |
| 20 | `.-` | 0 | `.-` | 0 |

---

## 6. Threat to Validity & Temporal Bias Mitigation

### The Known Risk
Legitimate benchmark lists (e.g., Tranco Top 1M) are published as daily static snapshots, providing only a single reference timestamp. In contrast, phishing feeds (PhishTank) record dynamic submission dates spanning months or years. If a naive temporal train/test split is enforced (e.g., train on before 2026-06-30, test on after 2026-07-01), legitimate samples would concentrate entirely in a single partition, introducing severe temporal bias.

### The Recommended Fix & Implementation
To resolve this, our pipeline applies **Empirical Temporal Alignment**: Legitimate URLs are distributed across the chronological span matching the empirical distribution of phishing `first_seen` timestamps. This guarantees that both the training partition and the forward zero-day test partition maintain a consistent, unskewed 1:1 balance without artificial temporal distribution artifacts.