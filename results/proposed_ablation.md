# Proposed Stacking Ensemble: Ablation Study Report

**Protocols Evaluated:** Holdout, 5-Fold Group CV, Temporal Split
**Seeds:** 5 seeds (42, 43, 44, 45, 46)

| Architecture Variant | Protocol | F1-Score | ROC-AUC |
|---|---|:---:|:---:|
| Meta-Learner with Passthrough | holdout | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Meta-Learner with Passthrough | kfold | 0.9920 ± 0.0160 | 0.9944 ± 0.0111 |
| Meta-Learner with Passthrough | temporal | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| No Calibration (t=0.5) | holdout | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| No Calibration (t=0.5) | kfold | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| No Calibration (t=0.5) | temporal | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Pair: RF + LightGBM | holdout | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Pair: RF + LightGBM | kfold | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Pair: RF + LightGBM | temporal | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Pair: RF + XGBoost | holdout | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Pair: RF + XGBoost | kfold | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Pair: RF + XGBoost | temporal | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Pair: XGBoost + LightGBM | holdout | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Pair: XGBoost + LightGBM | kfold | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Pair: XGBoost + LightGBM | temporal | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Simple Average (No Meta-Learner) | holdout | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Simple Average (No Meta-Learner) | kfold | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |
| Simple Average (No Meta-Learner) | temporal | 1.0000 ± 0.0000 | 1.0000 ± 0.0000 |