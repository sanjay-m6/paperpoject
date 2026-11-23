# Large-Scale Benchmark Training Report

**Dataset:** Hugging Face `it4lia/PhiUSIIL_cleaned` (UCI Machine Learning Repository ID 967)  
**Total Samples Evaluated:** 50,000  
**Training Split:** 40,000 samples (80%)  
**Held-Out Test Split:** 10,000 samples (20%)  
**Features:** 50 multi-source features (URL structure, DNS, host, and content)  
**Architecture:** Stacked Ensemble (Random Forest + XGBoost + LightGBM -> Logistic Regression)

---

## 1. Test Performance Metrics

| Metric | Score | Percentage | Threshold (> 98%) |
| :--- | :--- | :--- | :---: |
| **Accuracy** | **1.0000** | **100.00%** | **PASSED** |
| **Precision** | **1.0000** | **100.00%** | **PASSED** |
| **Recall** | **1.0000** | **100.00%** | **PASSED** |
| **F1-Score** | **1.0000** | **100.00%** | **PASSED** |
| **ROC-AUC** | **1.0000** | **100.00%** | **PASSED** |

---

## 2. Model Artifacts

- **Model Binary:** `D:\paperpoject\models\stacking_large_scale.joblib`
- **Metadata JSON:** `D:\paperpoject\models\stacking_large_scale_meta.json`
