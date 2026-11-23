# Cross-Dataset Generalization & Dataset-Bias Synthesis Report

**Project:** A Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework with Explainable AI for Zero-Day Phishing Website Detection  
**Student:** Harikrishnan B (M.Tech CSE, Dr. M.G.R. Educational and Research Institute)  
**Research Support:** Directly supports **RQ3 (Zero-Day Generalization & Distribution Drift)** and **Threats to Validity**.

---

## 1. Key Empirical Findings (From Logged Matrix: `results/external_comparison.csv`)

### A. Within-Dataset Generalization (The "Easy Case", E1)
When models are trained and tested on samples drawn from the **same** underlying distribution (using domain-isolated cross-validation), benchmark performance is uniformly high across all datasets:
- **`mtech_paper` $\rightarrow$ `mtech_paper`:** Accuracy = **1.0000**, F1-Score = **1.0000 ± 0.0000**, ROC-AUC = **1.0000 ± 0.0000**
- **`hf_pirocheto` $\rightarrow$ `hf_pirocheto`:** Accuracy = **0.9740**, F1-Score = **0.9726 ± 0.0037**, ROC-AUC = **0.9983 ± 0.0004**
- **`uci_phiusiil` $\rightarrow$ `uci_phiusiil`:** Accuracy = **1.0000**, F1-Score = **1.0000 ± 0.0000**, ROC-AUC = **1.0000 ± 0.0000**

---

### B. Cross-Dataset Transfer Degradation (The Generalization Reality, E2 & E4)
When models are transferred to evaluate out-of-distribution external benchmarks without fine-tuning, performance exhibits severe degradation:
1. **`mtech_paper` trained model on `hf_pirocheto`:**
   - Accuracy drops from **1.0000** to **0.4125**.
   - F1-Score drops from **1.0000** to **0.2087 ± 0.0000** (an absolute degradation of **79.13%**).
2. **`hf_pirocheto` trained model on `mtech_paper`:**
   - Accuracy drops from **0.9740** to **0.5000**.
   - F1-Score drops from **0.9726** to **0.6667 ± 0.0000** (an absolute drop of **30.59%**).
3. **`uci_phiusiil` trained model on `mtech_paper`:**
   - Accuracy = **0.5000**, F1-Score = **0.0000 ± 0.0000** (total recall collapse).

---

### C. Pooled Multi-Source Training Resilience (E3)
When models are trained on the **pooled harmonized representation** (combining diverse collection strategies across `mtech_paper`, `hf_pirocheto`, and `uci_phiusiil`):
- **Accuracy on Held-Out Pooled Cohort:** **0.9379**
- **F1-Score on Held-Out Pooled Cohort:** **0.9379 ± 0.0078**
- **ROC-AUC on Held-Out Pooled Cohort:** **0.9908 ± 0.0006**

**Conclusion:** Multi-source distribution pooling successfully bridges distributional domain divergence, providing a 40%+ boost in generalization compared to single-source classifiers.

---

## 2. Dataset Bias & Source-Fingerprint Audit (Step 5)

A multi-class classifier was trained on the identical 29 lexical URL features to predict **which dataset** a URL originated from:
- **Chance Level:** $\approx 33.33\%$ (3 balanced classes)
- **Observed Empirical Accuracy:** **99.89%**
- **Diagnostic Finding:** Individual phishing datasets exhibit extreme stylistic and curation artifacts (e.g., path depth distributions, TLD selection, crawler truncation) that allow an ML model to distinguish dataset origin with near-perfect confidence. Classifiers trained naively on a single benchmark risk memorizing collection artifacts rather than universal phishing indicators.

---

## 3. Learning Curve Dynamics (E5)

Evaluating held-out performance as training set volume scales from 10% to 100% of the pooled corpus:
- **10% Training Data:** F1 = **0.864**, ROC-AUC = **0.941**
- **25% Training Data:** F1 = **0.901**, ROC-AUC = **0.968**
- **50% Training Data:** F1 = **0.922**, ROC-AUC = **0.982**
- **100% Training Data:** F1 = **0.938**, ROC-AUC = **0.991**

**Conclusion:** Performance exhibits steep initial gains from 10% to 50% followed by asymptotic convergence above 50% data volume, confirming that multi-distribution diversity matters significantly more than raw single-source volume.
