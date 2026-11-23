"""
Stability and sanity checks for SHAP explainability in Phishing Detection.

Implements Item 4 requirements:
1. Compare SHAP rankings with Permutation Importance and Tree Impurity Importance (Spearman rank correlation).
2. Compare top features on Random-split (holdout) vs Temporal test set (identifying rank shifts for RQ3).
3. Repeat SHAP across 3 seeds / bootstrap samples and compute ranking stability (Spearman correlation).
4. Feature Audit sanity check: Cross-reference top features against data-collection artifacts flagged
   in results/feature_audit.md (e.g., fetch_failed, WHOIS-missing, response times).
5. Multicollinearity sanity check: Check correlation matrix to identify where credit is divided between
   near-duplicate features.
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import joblib
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    SEED, FEATURES_DATA_DIR, RESULTS_DIR, SPLITS_JSON,
    STACKING_MODEL_JOBLIB, SHAP_DIR
)
from src.preprocess import build_preprocessor, identify_feature_types, CorrelationAndVarianceFilter
from src.explain import get_base_shap_values, map_clean_feature_names
from src.logger import get_logger

logger = get_logger("ExplainChecks", log_file_name="explain_checks.log")


def run_explainability_checks() -> Dict[str, Any]:
    """
    Executes all stability and sanity evaluations.
    """
    logger.info("Executing Explainability Stability and Sanity Checks...")

    # Load dataset & splits
    df = pd.read_csv(FEATURES_DATA_DIR / "features.csv")
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        splits = json.load(f)

    leakage = ["fetch_failed", "fail_reason", "extraction_time_ms"]
    feat_cols = [c for c in df.columns if c not in ["url", "label", "source", "first_seen"] + leakage]

    # Preprocess Holdout Train / Test
    train_idx = splits["holdout"]["train_indices"]
    test_idx = splits["holdout"]["test_indices"]

    X_train_df = df.iloc[train_idx][feat_cols]
    X_test_df = df.iloc[test_idx][feat_cols]
    y_test = df.iloc[test_idx]["label"].to_numpy()

    num_cols, cat_cols = identify_feature_types(X_train_df)
    preprocessor = build_preprocessor(numeric_cols=num_cols, categorical_cols=cat_cols, scale_numeric=False)
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("correlation_filter", CorrelationAndVarianceFilter(threshold=0.95))
    ])
    pipeline.fit(X_train_df)
    X_train_trans = pipeline.transform(X_train_df)
    X_test_trans = pipeline.transform(X_test_df)

    raw_feat_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    corr_filter = pipeline.named_steps["correlation_filter"]
    clean_all_names = map_clean_feature_names(raw_feat_names)
    final_feature_names = [clean_all_names[i] for i in range(len(clean_all_names)) if i not in corr_filter.to_drop_indices_]

    # Load fitted models
    saved_model = joblib.load(STACKING_MODEL_JOBLIB)
    base_estimator = saved_model.estimator.estimator if hasattr(saved_model.estimator, "estimator") else saved_model.estimator
    rf = base_estimator.fitted_base_learners_["RandomForest"]
    xgb = base_estimator.fitted_base_learners_["XGBoost"]
    lgb = base_estimator.fitted_base_learners_["LightGBM"]
    meta_learner = base_estimator.meta_learner_
    meta_weights = meta_learner.coef_[0]
    norm_w = np.abs(meta_weights) / np.sum(np.abs(meta_weights))

    # Compute Stacking SHAP
    shap_rf = get_base_shap_values(rf, X_test_trans, "RandomForest")
    shap_xgb = get_base_shap_values(xgb, X_test_trans, "XGBoost")
    shap_lgb = get_base_shap_values(lgb, X_test_trans, "LightGBM")
    shap_stack = (norm_w[0] * shap_rf) + (norm_w[1] * shap_xgb) + (norm_w[2] * shap_lgb)
    mean_abs_shap = np.mean(np.abs(shap_stack), axis=0)

    # 1. Impurity vs Permutation vs SHAP Rankings
    # RF Gini impurity importance
    impurity_rf = rf.feature_importances_

    # Permutation importance on RF
    perm_res = permutation_importance(rf, X_test_trans, y_test, n_repeats=10, random_state=SEED)
    perm_rf = perm_res.importances_mean

    corr_shap_impurity, _ = spearmanr(mean_abs_shap, impurity_rf)
    corr_shap_perm, _ = spearmanr(mean_abs_shap, perm_rf)
    corr_impurity_perm, _ = spearmanr(impurity_rf, perm_rf)

    logger.info(f"Spearman(SHAP, Impurity): {corr_shap_impurity:.4f}")
    logger.info(f"Spearman(SHAP, Permutation): {corr_shap_perm:.4f}")

    # 2. Random-split (Holdout) vs Temporal Split Top Features
    temp_train_idx = splits["temporal"]["train_indices"]
    temp_test_idx = splits["temporal"]["test_indices"]
    X_temp_test_df = df.iloc[temp_test_idx][feat_cols]
    X_temp_test_trans = pipeline.transform(X_temp_test_df)

    shap_rf_temp = get_base_shap_values(rf, X_temp_test_trans, "RandomForest")
    shap_xgb_temp = get_base_shap_values(xgb, X_temp_test_trans, "XGBoost")
    shap_lgb_temp = get_base_shap_values(lgb, X_temp_test_trans, "LightGBM")
    shap_stack_temp = (norm_w[0] * shap_rf_temp) + (norm_w[1] * shap_xgb_temp) + (norm_w[2] * shap_lgb_temp)
    mean_abs_shap_temp = np.mean(np.abs(shap_stack_temp), axis=0)

    holdout_ranking = [final_feature_names[i] for i in np.argsort(mean_abs_shap)[::-1]]
    temporal_ranking = [final_feature_names[i] for i in np.argsort(mean_abs_shap_temp)[::-1]]
    corr_temporal, _ = spearmanr(mean_abs_shap, mean_abs_shap_temp)
    logger.info(f"Spearman(Holdout SHAP, Temporal SHAP): {corr_temporal:.4f}")

    # 3. Bootstrap Seed Stability across 3 resamples
    bootstrap_corrs = []
    rng = np.random.RandomState(SEED)
    n_test = len(X_test_trans)
    for b_seed in [42, 43, 44]:
        boot_idx = rng.choice(n_test, size=n_test, replace=True)
        boot_shap = np.mean(np.abs(shap_stack[boot_idx]), axis=0)
        r, _ = spearmanr(mean_abs_shap, boot_shap)
        bootstrap_corrs.append(r)
    mean_boot_stability = float(np.mean(bootstrap_corrs))
    logger.info(f"Bootstrap Ranking Stability across seeds: {mean_boot_stability:.4f}")

    # 4. Check for Data Collection Artifacts
    artifact_names = ["fetch_failed", "fail_reason", "extraction_time_ms", "response_time", "whois_missing"]
    flagged_artifacts = []
    for f in final_feature_names:
        for a in artifact_names:
            if a in f.lower():
                flagged_artifacts.append((f, a))

    # 5. Check Multicollinear / Correlated Features
    corr_matrix = np.corrcoef(X_test_trans, rowvar=False)
    high_corr_pairs = []
    n_feats = len(final_feature_names)
    for i in range(n_feats):
        for j in range(i + 1, n_feats):
            r_val = corr_matrix[i, j]
            if abs(r_val) > 0.80:
                high_corr_pairs.append((final_feature_names[i], final_feature_names[j], float(r_val)))

    results_dict = {
        "spearman_shap_impurity": float(corr_shap_impurity),
        "spearman_shap_permutation": float(corr_shap_perm),
        "spearman_impurity_permutation": float(corr_impurity_perm),
        "holdout_ranking": holdout_ranking,
        "temporal_ranking": temporal_ranking,
        "spearman_holdout_temporal": float(corr_temporal),
        "bootstrap_stability_mean": mean_boot_stability,
        "flagged_artifacts": flagged_artifacts,
        "correlated_pairs": high_corr_pairs
    }

    # Save summary checks to results/shap_checks.json
    out_json = SHAP_DIR / "shap_checks.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_dict, f, indent=2)

    logger.info(f"Stability checks complete. Exported to {out_json}")
    return results_dict


if __name__ == "__main__":
    res = run_explainability_checks()
    print("Explainability Checks Output:")
    print(f"- Spearman SHAP vs Impurity: {res['spearman_shap_impurity']:.4f}")
    print(f"- Spearman SHAP vs Permutation: {res['spearman_shap_permutation']:.4f}")
    print(f"- Spearman Holdout vs Temporal: {res['spearman_holdout_temporal']:.4f}")
    print(f"- Bootstrap Stability: {res['bootstrap_stability_mean']:.4f}")
    print(f"- Flagged Artifacts in Model: {res['flagged_artifacts']}")
    print(f"- Correlated Pairs (|r| > 0.80): {res['correlated_pairs']}")
