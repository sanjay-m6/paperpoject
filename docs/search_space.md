# Hyperparameter Optimization Search Space Specification

**Project:** Hybrid Multi-Source Feature Fusion and Stacked Ensemble Framework for Zero-Day Phishing Website Detection  
**Module:** Phase 8 Hyperparameter Optimization (`src/tune.py`)  
**Optimizer:** Optuna (TPESampler with MedianPruner)  
**Tuning Budget:** 20 trials per model (identical budget applied to proposed model and all baselines)  
**Objective:** Maximization of out-of-fold F1-Score on inner StratifiedGroupKFold splits within the training partition only.

---

## 1. Base Learners Search Space

### A. Random Forest (`RandomForestClassifier`)
| Hyperparameter | Type | Range / Distribution | Description |
|---|:---:|:---:|---|
| `n_estimators` | int | `[50, 200]` (step 25) | Number of decision trees in forest |
| `max_depth` | int | `[5, 25]` | Maximum depth of each decision tree |
| `min_samples_split` | int | `[2, 10]` | Minimum samples required to split internal node |
| `min_samples_leaf` | int | `[1, 5]` | Minimum samples required at leaf node |
| `max_features` | categorical | `['sqrt', 'log2', 0.5, 0.8]` | Fraction or mode of features considered per split |
| `criterion` | categorical | `['gini', 'entropy']` | Impurity measurement function |

### B. XGBoost (`XGBClassifier`)
| Hyperparameter | Type | Range / Distribution | Description |
|---|:---:|:---:|---|
| `n_estimators` | int | `[50, 250]` (step 25) | Number of boosting rounds |
| `max_depth` | int | `[3, 10]` | Maximum depth of booster trees |
| `learning_rate` | float | `[0.01, 0.3]` (log scale) | Step size shrinkage (eta) |
| `subsample` | float | `[0.6, 1.0]` (step 0.1) | Subsample ratio of training instances |
| `colsample_bytree` | float | `[0.6, 1.0]` (step 0.1) | Subsample ratio of columns when constructing each tree |
| `gamma` | float | `[0.0, 5.0]` | Minimum loss reduction required to make partition |
| `min_child_weight` | int | `[1, 10]` | Minimum sum of instance weight in a child |

### C. LightGBM (`LGBMClassifier`)
| Hyperparameter | Type | Range / Distribution | Description |
|---|:---:|:---:|---|
| `n_estimators` | int | `[50, 250]` (step 25) | Number of boosted trees to fit |
| `max_depth` | int | `[3, 10]` | Maximum tree depth (-1 for unlimited) |
| `num_leaves` | int | `[15, 63]` | Maximum number of leaves in one tree |
| `learning_rate` | float | `[0.01, 0.3]` (log scale) | Boosting learning rate |
| `subsample` | float | `[0.6, 1.0]` (step 0.1) | Subsample ratio of training data |
| `colsample_bytree` | float | `[0.6, 1.0]` (step 0.1) | Feature subsampling ratio |
| `min_child_samples`| int | `[5, 20]` | Minimum number of data needed in child leaf |

---

## 2. Meta-Learner Search Space

### Logistic Regression (`LogisticRegression`)
| Hyperparameter | Type | Range / Distribution | Description |
|---|:---:|:---:|---|
| `C` | float | `[0.01, 100.0]` (log scale) | Inverse regularization strength |
| `solver` | categorical | `['lbfgs', 'liblinear']` | Optimization algorithm |
| `penalty` | categorical | `['l2']` | Regularization norm (L2 penalty) |
| `max_iter` | int | `[500, 2000]` | Maximum solver iterations for convergence |

---

## 3. Baseline Comparison Search Space

### Decision Tree (`DecisionTreeClassifier`)
| Hyperparameter | Type | Range / Distribution | Description |
|---|:---:|:---:|---|
| `max_depth` | int | `[3, 20]` | Maximum depth of tree |
| `min_samples_split` | int | `[2, 15]` | Minimum samples to split node |
| `min_samples_leaf` | int | `[1, 8]` | Minimum samples at leaf node |
| `criterion` | categorical | `['gini', 'entropy']` | Split criterion |

---

## 4. Strict Validation Protocol

- **Group-Level Isolation:** Inner cross-validation utilizes `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=42)` grouped by apex domain.
- **Zero Test Contamination:** No validation sample in the inner folds shares a registered domain with training samples in that fold. Test partitions (Holdout test, KFold test fold, and Temporal future window) are strictly isolated and never accessed during Optuna trials.
- **Fair Comparison:** All baseline models (DT, LR, RF, XGB, LGBM) and the proposed stacking ensemble receive exactly 20 optimization trials.
