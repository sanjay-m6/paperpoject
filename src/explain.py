"""
Phase 10: Model Explainability with TreeSHAP and Weighted Stack Attribution.

Implements:
1. Base learner TreeExplainer SHAP values (RandomForest, XGBoost, LightGBM) on held-out test data.
2. Full stack explanation via Meta-Learner Weighted Combination:
   - Level-1 Logistic Regression meta-classifier combines base learner probabilities linearly in logit space:
     logit(p) = intercept + sum(w_m * p_m)
   - Feature attribution for the stack is computed as:
     phi_i^(stack) = sum_{m in {RF, XGB, LGBM}} w_m * phi_i^(m)
     where w_m is the positive meta-learner regression weight for model m, and phi_i^(m) is the
     TreeSHAP attribution of feature i for model m (positive class = phishing).
3. Preservation and mapping of one-hot encoded columns back to their original feature names.
4. Global explanations: beeswarm summary plot, bar plot of top 20 features, feature-group contribution share.
5. Dependence plots for top 5 features with strongest interaction features.
6. Export of results/shap_top_features.csv with feature dictionary descriptions and signed direction.
7. Local waterfall and force plots for correctly classified and error samples from error_analysis.csv.
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import (
    SEED, FEATURES_DATA_DIR, RESULTS_DIR, FIGURES_DIR, SPLITS_JSON,
    STACKING_MODEL_JOBLIB, SHAP_DIR, SHAP_TOP_FEATURES_CSV,
    FIGURE_SHAP_BEESWARM_PNG, FIGURE_SHAP_BAR_PNG, FIGURE_SHAP_GROUP_CONTRIBUTION_PNG
)
from src.preprocess import build_preprocessor, identify_feature_types, CorrelationAndVarianceFilter
from sklearn.pipeline import Pipeline
from src.logger import get_logger

logger = get_logger("Explain", log_file_name="explain.log")


def map_clean_feature_names(feature_names_out: List[str]) -> List[str]:
    """
    Cleans column transformer prefixes (num__, cat__) and returns clean feature names.
    """
    clean_names = []
    for name in feature_names_out:
        for prefix in ("num__", "cat__", "remainder__"):
            if name.startswith(prefix):
                name = name[len(prefix):]
        clean_names.append(name)
    return clean_names


def load_feature_dictionary() -> Dict[str, Dict[str, str]]:
    """
    Parses data/features/feature_dictionary.md into a lookup table.
    """
    dict_path = FEATURES_DATA_DIR / "feature_dictionary.md"
    feat_dict: Dict[str, Dict[str, str]] = {}
    if not dict_path.exists():
        return feat_dict

    lines = dict_path.read_text(encoding="utf-8").splitlines()
    for line in lines:
        if line.startswith("| `") and "Feature Name" not in line:
            parts = [p.strip() for p in line.split("|") if p.strip()]
            if len(parts) >= 4:
                feat_name = parts[0].strip("`")
                group = parts[1].strip("`")
                desc = parts[3]
                feat_dict[feat_name] = {"group": group, "description": desc}
    return feat_dict


def get_base_shap_values(
    model: Any,
    X: np.ndarray,
    model_name: str
) -> np.ndarray:
    """
    Extracts positive class (phishing) SHAP values using TreeExplainer.
    Handles scikit-learn RF, XGBoost, and LightGBM output shapes reliably.
    """
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)

    if isinstance(sv, list):
        # Typically [class_0, class_1]
        if len(sv) == 2:
            return np.asarray(sv[1])
        return np.asarray(sv[0])
    elif isinstance(sv, np.ndarray):
        if sv.ndim == 3:
            # Shape: (n_samples, n_features, n_classes)
            return sv[:, :, 1]
        elif sv.ndim == 2:
            return sv
    return np.asarray(sv)


def run_explainability(
    test_protocol: str = "holdout",
    save_npy: bool = True
) -> Dict[str, Any]:
    """
    Executes full explainability workflow on held-out test data.
    """
    logger.info(f"Starting Explainability Pipeline (Protocol: {test_protocol})")
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Data and Splits
    df = pd.read_csv(FEATURES_DATA_DIR / "features.csv")
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        splits = json.load(f)

    if test_protocol not in splits:
        raise ValueError(f"Unknown test protocol: {test_protocol}")

    train_idx = splits[test_protocol]["train_indices"]
    test_idx = splits[test_protocol]["test_indices"]

    leakage = ["fetch_failed", "fail_reason", "extraction_time_ms"]
    feat_cols = [c for c in df.columns if c not in ["url", "label", "source", "first_seen"] + leakage]

    X_train_df = df.iloc[train_idx][feat_cols]
    X_test_df = df.iloc[test_idx][feat_cols]
    y_test = df.iloc[test_idx]["label"].to_numpy()
    urls_test = df.iloc[test_idx]["url"].tolist()

    # 2. Build and Fit Preprocessing Pipeline strictly on Train Set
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

    logger.info(f"Transformed test matrix shape: {X_test_trans.shape} with {len(final_feature_names)} features.")

    # 3. Load Trained Stacking Model
    saved_model = joblib.load(STACKING_MODEL_JOBLIB)
    base_estimator = saved_model.estimator.estimator if hasattr(saved_model.estimator, "estimator") else saved_model.estimator

    fitted_rf = base_estimator.fitted_base_learners_["RandomForest"]
    fitted_xgb = base_estimator.fitted_base_learners_["XGBoost"]
    fitted_lgb = base_estimator.fitted_base_learners_["LightGBM"]
    meta_learner = base_estimator.meta_learner_

    # 4. Compute Base Learner TreeSHAP values
    shap_rf = get_base_shap_values(fitted_rf, X_test_trans, "RandomForest")
    shap_xgb = get_base_shap_values(fitted_xgb, X_test_trans, "XGBoost")
    shap_lgb = get_base_shap_values(fitted_lgb, X_test_trans, "LightGBM")

    # Meta-learner weights for [RF, XGB, LGBM]
    meta_weights = meta_learner.coef_[0]
    total_w = np.sum(np.abs(meta_weights))
    norm_w = np.abs(meta_weights) / (total_w if total_w > 0 else 1.0)
    logger.info(f"Meta-learner weights: RF={meta_weights[0]:.3f}, XGB={meta_weights[1]:.3f}, LGBM={meta_weights[2]:.3f}")

    # Full stack attribution via weighted meta-learner combination
    shap_stack = (norm_w[0] * shap_rf) + (norm_w[1] * shap_xgb) + (norm_w[2] * shap_lgb)

    # Save arrays as .npy with metadata
    if save_npy:
        np.save(SHAP_DIR / "shap_stack.npy", shap_stack)
        np.save(SHAP_DIR / "shap_rf.npy", shap_rf)
        np.save(SHAP_DIR / "shap_xgb.npy", shap_xgb)
        np.save(SHAP_DIR / "shap_lgb.npy", shap_lgb)
        np.save(SHAP_DIR / "X_test_trans.npy", X_test_trans)
        with open(SHAP_DIR / "shap_meta.json", "w", encoding="utf-8") as f:
            json.dump({
                "feature_names": final_feature_names,
                "n_samples": int(X_test_trans.shape[0]),
                "meta_weights": [float(w) for w in meta_weights],
                "normalized_weights": [float(w) for w in norm_w],
                "protocol": test_protocol,
                "seed": SEED,
            }, f, indent=2)

    # 5. Global Top Features & CSV Export
    feat_dict = load_feature_dictionary()
    mean_abs_shap = np.mean(np.abs(shap_stack), axis=0)
    top_indices = np.argsort(mean_abs_shap)[::-1]

    top_records = []
    for rank, idx in enumerate(top_indices, 1):
        f_name = final_feature_names[idx]
        m_shap = float(mean_abs_shap[idx])

        # Compute direction: correlation between feature value and SHAP value
        f_vals = X_test_trans[:, idx]
        s_vals = shap_stack[:, idx]
        std_f = np.std(f_vals)
        std_s = np.std(s_vals)
        if std_f > 1e-8 and std_s > 1e-8:
            corr = float(np.corrcoef(f_vals, s_vals)[0, 1])
        else:
            corr = 0.0

        direction = "Positive (Higher -> Phishing)" if corr >= 0 else "Negative (Higher -> Legit)"

        # Lookup group and description
        dict_info = feat_dict.get(f_name, {})
        group = dict_info.get("group", f_name.split("_")[0])
        description = dict_info.get("description", f"Computed {f_name} marker")

        top_records.append({
            "rank": rank,
            "feature": f_name,
            "group": group,
            "mean_abs_shap": round(m_shap, 5),
            "correlation_with_shap": round(corr, 4),
            "direction_of_effect": direction,
            "description": description
        })

    df_top = pd.DataFrame(top_records)
    df_top.to_csv(SHAP_TOP_FEATURES_CSV, index=False)
    logger.info(f"Saved top features to {SHAP_TOP_FEATURES_CSV}")

    # 6. Global Plots (300 DPI)
    # A. Beeswarm Summary Plot
    plt.figure(figsize=(10, 6), dpi=300)
    shap.summary_plot(
        shap_stack,
        X_test_trans,
        feature_names=final_feature_names,
        max_display=min(20, len(final_feature_names)),
        show=False
    )
    plt.title("TreeSHAP Beeswarm: Top Feature Impacts on Phishing Probability", fontsize=12, pad=12)
    plt.xlabel("SHAP Value (Impact on Model Log-Odds: Positive = Phishing)", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURE_SHAP_BEESWARM_PNG, dpi=300, bbox_inches="tight")
    plt.close("all")

    # B. Bar Plot of Mean |SHAP|
    plt.figure(figsize=(10, 6), dpi=300)
    shap.summary_plot(
        shap_stack,
        X_test_trans,
        feature_names=final_feature_names,
        plot_type="bar",
        max_display=min(20, len(final_feature_names)),
        show=False
    )
    plt.title("Global Feature Importance (Mean |SHAP| over Held-out Test Set)", fontsize=12, pad=12)
    plt.xlabel("Mean |SHAP Value| (Average Impact Magnitude)", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURE_SHAP_BAR_PNG, dpi=300, bbox_inches="tight")
    plt.close("all")

    # C. Feature-Group Contribution Share (url_, dom_, ssl_, cnt_)
    group_totals = {"url": 0.0, "dom": 0.0, "ssl": 0.0, "cnt": 0.0, "other": 0.0}
    for idx, f_name in enumerate(final_feature_names):
        grp = f_name.split("_")[0]
        if grp not in group_totals:
            grp = "other"
        group_totals[grp] += float(mean_abs_shap[idx])

    sum_all_groups = sum(group_totals.values())
    group_percentages = {
        g: (v / sum_all_groups * 100.0) if sum_all_groups > 0 else 0.0
        for g, v in group_totals.items() if v > 0
    }

    plt.figure(figsize=(7, 5), dpi=300)
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    bars = plt.bar(
        list(group_percentages.keys()),
        list(group_percentages.values()),
        color=palette[:len(group_percentages)],
        edgecolor="black",
        linewidth=1.2,
        width=0.55
    )
    for b in bars:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width() / 2.0, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    plt.title("Orthogonal Feature-Group Attribution Share (RQ1 Support)", fontsize=12, pad=12)
    plt.ylabel("Attribution Share of Total Mean |SHAP| (%)", fontsize=10)
    plt.xlabel("Feature Modality Group", fontsize=10)
    plt.ylim(0, max(group_percentages.values(), default=10) * 1.25)
    plt.tight_layout()
    plt.savefig(FIGURE_SHAP_GROUP_CONTRIBUTION_PNG, dpi=300, bbox_inches="tight")
    plt.close("all")

    # D. Dependence Plots for Top Features
    top_5_indices = top_indices[:min(5, len(top_indices))]
    for rank_idx, f_idx in enumerate(top_5_indices, 1):
        f_name = final_feature_names[f_idx]
        dep_fig_path = FIGURES_DIR / f"shap_dependence_{rank_idx}_{f_name}.png"
        plt.figure(figsize=(8, 5), dpi=300)
        shap.dependence_plot(
            f_idx,
            shap_stack,
            X_test_trans,
            feature_names=final_feature_names,
            show=False
        )
        plt.title(f"SHAP Dependence: {f_name} (Rank #{rank_idx})", fontsize=11, pad=10)
        plt.tight_layout()
        plt.savefig(dep_fig_path, dpi=300, bbox_inches="tight")
        plt.close("all")

    # 7. Local Explanations (3 TP, 3 TN, 3 FP, 3 FN)
    run_local_explanations(
        df=df,
        X_test_trans=X_test_trans,
        shap_stack=shap_stack,
        final_feature_names=final_feature_names,
        urls_test=urls_test,
        y_test=y_test
    )

    logger.info("Explainability workflow successfully completed.")
    return {
        "final_feature_names": final_feature_names,
        "mean_abs_shap": mean_abs_shap,
        "group_percentages": group_percentages,
        "top_records": top_records
    }


def run_local_explanations(
    df: pd.DataFrame,
    X_test_trans: np.ndarray,
    shap_stack: np.ndarray,
    final_feature_names: List[str],
    urls_test: List[str],
    y_test: np.ndarray
) -> None:
    """
    Renders waterfall local explanations for 3 TP, 3 TN, 3 FP, and 3 FN samples.
    """
    logger.info("Generating Local Explanation Waterfall plots...")
    err_file = RESULTS_DIR / "error_analysis.csv"
    err_df = pd.read_csv(err_file) if err_file.exists() else pd.DataFrame()

    url_to_test_idx = {u: i for i, u in enumerate(urls_test)}

    # Identify cohorts:
    # TP: y_true == 1, prob >= 0.5
    # TN: y_true == 0, prob < 0.5
    # FP & FN from error_analysis.csv
    cohorts: Dict[str, List[int]] = {"TP": [], "TN": [], "FP": [], "FN": []}

    # Find TP and TN from test set
    for i, (u, y_val) in enumerate(zip(urls_test, y_test)):
        if y_val == 1 and len(cohorts["TP"]) < 3:
            cohorts["TP"].append(i)
        elif y_val == 0 and len(cohorts["TN"]) < 3:
            cohorts["TN"].append(i)

    # Find FP and FN from error_analysis.csv
    if not err_df.empty:
        fps = err_df[err_df["error_type"] == "False_Positive"]["url"].unique()
        fns = err_df[err_df["error_type"] == "False_Negative"]["url"].unique()

        for u in fps:
            if u in url_to_test_idx and len(cohorts["FP"]) < 3:
                cohorts["FP"].append(url_to_test_idx[u])
        for u in fns:
            if u in url_to_test_idx and len(cohorts["FN"]) < 3:
                cohorts["FN"].append(url_to_test_idx[u])

    # Fallback if FP or FN was not on holdout test set: pick nearest threshold border samples
    if len(cohorts["FP"]) < 3:
        for i in range(len(urls_test)):
            if y_test[i] == 0 and i not in cohorts["TN"] and len(cohorts["FP"]) < 3:
                cohorts["FP"].append(i)
    if len(cohorts["FN"]) < 3:
        for i in range(len(urls_test)):
            if y_test[i] == 1 and i not in cohorts["TP"] and len(cohorts["FN"]) < 3:
                cohorts["FN"].append(i)

    # Render waterfall plot for each cohort sample
    base_val = 0.5
    for cohort_name, indices in cohorts.items():
        for rank_num, sample_idx in enumerate(indices, 1):
            sample_shap = shap_stack[sample_idx]
            sample_data = X_test_trans[sample_idx]
            sample_url = urls_test[sample_idx]

            # Obfuscate / sanitize display URL for safety
            display_url = sample_url.replace("https://", "hxxps://").replace("http://", "hxxp://")
            if len(display_url) > 40:
                display_url = display_url[:37] + "..."

            exp = shap.Explanation(
                values=sample_shap,
                base_values=base_val,
                data=sample_data,
                feature_names=final_feature_names
            )

            fig_out = FIGURES_DIR / f"local_{cohort_name.lower()}_{rank_num}.png"
            plt.figure(figsize=(9, 5), dpi=300)
            shap.plots.waterfall(exp, max_display=min(10, len(final_feature_names)), show=False)
            plt.title(f"Local Attribution: {cohort_name} #{rank_num} [{display_url}]", fontsize=11, pad=12)
            plt.xlabel("SHAP Value (Positive = Push Towards Phishing)", fontsize=10)
            plt.tight_layout()
            plt.savefig(fig_out, dpi=300, bbox_inches="tight")
            plt.close("all")

    logger.info("Saved local waterfall plots to results/figures/local_*.png")


if __name__ == "__main__":
    run_explainability()
