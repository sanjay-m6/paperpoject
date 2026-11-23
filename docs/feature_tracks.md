# Cross-Dataset Feature Tracks Architecture

**Project:** A Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection  

---

## 1. Track A: Standardized URL-Only Lexical Features (Cross-Dataset Primary Track)

To guarantee scientific comparability and eliminate cross-dataset feature mismatch:
- All datasets with raw URL strings (`mtech_paper`, `hf_pirocheto`, `uci_phiusiil`) are processed through the identical offline lexical feature extractor (`src/features/url_features.py`).
- **Included Features:** Standardized 29 URL lexical attributes (`url_length`, `url_host_length`, `url_path_length`, `url_query_length`, `url_count_dots`, `url_count_hyphens`, `url_count_digits`, `url_digit_ratio`, `url_host_entropy`, `url_path_entropy`, `url_subdomain_count`, etc.).
- **Advantages:**
  1. Identical feature space across all datasets.
  2. Zero live network fetch required (no dead-link / offline timeout failure bias).
  3. Clean cross-dataset transfer testing (Train on Dataset A, Test on Dataset B).

---

## 2. Track B: Native Precomputed Features Track

- Used exclusively for datasets providing precomputed feature matrices (such as `hf_pirocheto`'s 87 Hannousse features).
- **Rule:** Never mix native precomputed features with recomputed `url_` features without explicit mathematical equivalence mapping. Native features remain isolated in their own within-dataset benchmark track.
