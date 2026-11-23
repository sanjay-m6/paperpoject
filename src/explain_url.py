"""
Fast inference explainer for individual URL predictions.

Item 5 Requirements:
Export explain_url(features_row, top_k=5) -> List[Dict[str, Any]]
Keys: {feature, value, contribution, direction, plain_text}
Uses cached explainers and preprocessors to run in under 1 second per URL.
"""

import sys
import time
import json
from pathlib import Path
from typing import Dict, List, Any, Optional, Union

import numpy as np
import pandas as pd
import joblib
import shap

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    STACKING_MODEL_JOBLIB, FEATURES_DATA_DIR, SPLITS_JSON, SEED
)
from src.preprocess import build_preprocessor, identify_feature_types, CorrelationAndVarianceFilter
from src.explanations_text import get_feature_plain_text
from src.explain import map_clean_feature_names, get_base_shap_values
from sklearn.pipeline import Pipeline
from src.logger import get_logger

logger = get_logger("ExplainURL", log_file_name="explain_url.log")


class CachedUrlExplainer:
    """
    Singleton-style cached explainer holding the preprocessor, fitted base models,
    and TreeExplainers in memory for low-latency per-URL explanation (<1s).
    """
    def __init__(self):
        self._initialized: bool = False
        self.pipeline: Optional[Pipeline] = None
        self.feature_names: List[str] = []
        self.fitted_rf: Optional[Any] = None
        self.fitted_xgb: Optional[Any] = None
        self.fitted_lgb: Optional[Any] = None
        self.explainer_rf: Optional[shap.TreeExplainer] = None
        self.explainer_xgb: Optional[shap.TreeExplainer] = None
        self.explainer_lgb: Optional[shap.TreeExplainer] = None
        self.norm_meta_weights: np.ndarray = np.array([0.33, 0.33, 0.34])
        self.feat_cols: List[str] = []

    def initialize(self) -> None:
        """Loads and pre-caches models and explainers."""
        if self._initialized:
            return

        t0 = time.perf_counter()
        logger.info("Initializing CachedUrlExplainer...")

        # Load training feature set for pipeline fit
        df = pd.read_csv(FEATURES_DATA_DIR / "features.csv")
        with open(SPLITS_JSON, "r", encoding="utf-8") as f:
            splits = json.load(f)

        train_idx = splits["holdout"]["train_indices"]
        leakage = ["fetch_failed", "fail_reason", "extraction_time_ms"]
        self.feat_cols = [c for c in df.columns if c not in ["url", "label", "source", "first_seen"] + leakage]
        X_train_df = df.iloc[train_idx][self.feat_cols]

        num_cols, cat_cols = identify_feature_types(X_train_df)
        preprocessor = build_preprocessor(numeric_cols=num_cols, categorical_cols=cat_cols, scale_numeric=False)
        self.pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("correlation_filter", CorrelationAndVarianceFilter(threshold=0.95))
        ])
        self.pipeline.fit(X_train_df)

        raw_names = self.pipeline.named_steps["preprocessor"].get_feature_names_out()
        corr_filter = self.pipeline.named_steps["correlation_filter"]
        clean_names = map_clean_feature_names(raw_names)
        self.feature_names = [clean_names[i] for i in range(len(clean_names)) if i not in corr_filter.to_drop_indices_]

        # Load Stacking Model & Base Learners
        saved_model = joblib.load(STACKING_MODEL_JOBLIB)
        base_estimator = saved_model.estimator.estimator if hasattr(saved_model.estimator, "estimator") else saved_model.estimator
        self.fitted_rf = base_estimator.fitted_base_learners_["RandomForest"]
        self.fitted_xgb = base_estimator.fitted_base_learners_["XGBoost"]
        self.fitted_lgb = base_estimator.fitted_base_learners_["LightGBM"]

        meta_learner = base_estimator.meta_learner_
        meta_weights = meta_learner.coef_[0]
        self.norm_meta_weights = np.abs(meta_weights) / np.sum(np.abs(meta_weights))

        # Instantiate TreeExplainers once
        self.explainer_rf = shap.TreeExplainer(self.fitted_rf)
        self.explainer_xgb = shap.TreeExplainer(self.fitted_xgb)
        self.explainer_lgb = shap.TreeExplainer(self.fitted_lgb)

        self._initialized = True
        elapsed = time.perf_counter() - t0
        logger.info(f"CachedUrlExplainer initialized in {elapsed:.3f} seconds.")


# Global singleton instance
_EXPLAINER_INSTANCE: Optional[CachedUrlExplainer] = None


def get_cached_explainer() -> CachedUrlExplainer:
    """Returns initialized singleton explainer."""
    global _EXPLAINER_INSTANCE
    if _EXPLAINER_INSTANCE is None:
        _EXPLAINER_INSTANCE = CachedUrlExplainer()
        _EXPLAINER_INSTANCE.initialize()
    return _EXPLAINER_INSTANCE


def explain_url(
    features_row: Union[pd.Series, Dict[str, Any], pd.DataFrame],
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """
    Computes top-k SHAP feature contributions for a single URL record with plain-text summaries.
    Guaranteed runtime under 1.0 second per URL when using cached explainer.

    Args:
        features_row: Dictionary, Pandas Series, or single-row DataFrame of extracted features.
        top_k: Number of most impactful features to return (sorted by absolute SHAP contribution).

    Returns:
        List of dicts: [
            {
                "feature": str,
                "value": Any,
                "contribution": float,
                "direction": str,  # 'Phishing (+)' or 'Legitimate (-)'
                "plain_text": str
            },
            ...
        ]
    """
    start_t = time.perf_counter()
    explainer = get_cached_explainer()

    # Convert row to single-row DataFrame
    if isinstance(features_row, dict):
        df_single = pd.DataFrame([features_row])
    elif isinstance(features_row, pd.Series):
        df_single = pd.DataFrame([features_row.to_dict()])
    else:
        df_single = features_row.copy()

    # Ensure all required training feature columns exist
    for col in explainer.feat_cols:
        if col not in df_single.columns:
            df_single[col] = np.nan

    X_single_df = df_single[explainer.feat_cols]

    # Transform through fitted pipeline
    X_trans = explainer.pipeline.transform(X_single_df)

    # Compute SHAP from cached explainers
    sv_rf = explainer.explainer_rf.shap_values(X_trans)
    if isinstance(sv_rf, list) and len(sv_rf) == 2:
        sv_rf = sv_rf[1]
    elif isinstance(sv_rf, np.ndarray) and sv_rf.ndim == 3:
        sv_rf = sv_rf[:, :, 1]

    sv_xgb = explainer.explainer_xgb.shap_values(X_trans)
    if isinstance(sv_xgb, list) and len(sv_xgb) == 2:
        sv_xgb = sv_xgb[1]

    sv_lgb = explainer.explainer_lgb.shap_values(X_trans)
    if isinstance(sv_lgb, list) and len(sv_lgb) == 2:
        sv_lgb = sv_lgb[1]
    elif isinstance(sv_lgb, np.ndarray) and sv_lgb.ndim == 3:
        sv_lgb = sv_lgb[:, :, 1]

    w = explainer.norm_meta_weights
    shap_combined = (w[0] * np.asarray(sv_rf)[0]) + (w[1] * np.asarray(sv_xgb)[0]) + (w[2] * np.asarray(sv_lgb)[0])
    raw_vals = X_trans[0]

    # Rank by absolute SHAP contribution
    abs_shap = np.abs(shap_combined)
    ranked_indices = np.argsort(abs_shap)[::-1]

    k = min(top_k, len(ranked_indices))
    results: List[Dict[str, Any]] = []

    for idx in ranked_indices[:k]:
        f_name = explainer.feature_names[idx]
        val = raw_vals[idx]
        contrib = float(shap_combined[idx])
        direction = "Phishing (+)" if contrib >= 0 else "Legitimate (-)"
        plain_desc = get_feature_plain_text(f_name, val, contrib)

        results.append({
            "feature": f_name,
            "value": round(float(val), 4) if isinstance(val, (int, float, np.number)) else val,
            "contribution": round(contrib, 4),
            "direction": direction,
            "plain_text": plain_desc
        })

    elapsed_ms = (time.perf_counter() - start_t) * 1000.0
    logger.debug(f"explain_url executed in {elapsed_ms:.2f} ms")
    return results


if __name__ == "__main__":
    # Smoke run & benchmark runtime
    df_sample = pd.read_csv(FEATURES_DATA_DIR / "features.csv")
    test_row = df_sample.iloc[0]

    print("Benchmarking explain_url...")
    # First call (includes initialization)
    t0 = time.perf_counter()
    out = explain_url(test_row, top_k=5)
    t_first = (time.perf_counter() - t0) * 1000.0
    print(f"First call (with cache loading): {t_first:.2f} ms")

    # Subsequent call (pure cached inference)
    t1 = time.perf_counter()
    out2 = explain_url(test_row, top_k=5)
    t_cached = (time.perf_counter() - t1) * 1000.0
    print(f"Subsequent cached call: {t_cached:.2f} ms (Target < 1000 ms)")

    print("\nTop 5 Explanations for sample URL:")
    for item in out2:
        print(f"- {item['feature']} ({item['direction']}, contrib={item['contribution']:+.3f}): {item['plain_text']}")
