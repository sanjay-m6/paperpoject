"""
Feature selection module for Phishing Detection Framework.

Computes Mutual Information (mutual_info_classif) and Tree Gini Importance
(RandomForestClassifier) computed strictly inside training folds.
Identifies stable features selected in at least 4 of 5 training folds.

Outputs:
- results/feature_selection.csv
- results/feature_selection.md
- data/features/selected_features.json
"""

import json
from pathlib import Path
from typing import Dict, List, Any, Tuple, Optional
import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier

from src.config import (
    SEED, FEATURE_SELECTION_CSV, FEATURE_SELECTION_MD,
    SELECTED_FEATURES_JSON, SPLITS_JSON
)
from src.preprocess import build_full_pipeline, identify_feature_types
from src.splits import create_and_save_all_splits
from src.logger import get_logger

logger = get_logger("FeatureSelection", log_file_name="feature_selection.log")


def run_stable_feature_selection(
    df: pd.DataFrame,
    kfold_splits: Optional[List[Dict[str, Any]]] = None,
    top_k_per_fold: int = 35,
    min_fold_consensus: int = 4,
    scale_numeric: bool = False,
    exclude_leakage: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Executes cross-validated feature selection strictly on training partitions:
    1. Computes Mutual Information and Random Forest Gini Importance per fold.
    2. Identifies top features in each fold.
    3. Keeps stable features selected in at least 4 out of 5 folds.

    Args:
        df: Input DataFrame containing clean feature values.
        kfold_splits: List of fold index dictionaries (from splits.json).
        top_k_per_fold: Number of top candidate features retained per fold.
        min_fold_consensus: Minimum fold selections required (default: 4 of 5).
        scale_numeric: Whether numeric features are scaled.
        exclude_leakage: Whether leakage features are omitted.

    Returns:
        (ranking_dataframe, list_of_selected_features)
    """
    y = df["label"].to_numpy(dtype=int)

    if kfold_splits is None:
        splits_data = create_and_save_all_splits(df)
        kfold_splits = splits_data["kfold"]

    num_cols, cat_cols = identify_feature_types(df, exclude_leakage=exclude_leakage)
    raw_feature_cols = num_cols + cat_cols

    n_folds = len(kfold_splits)
    fold_feature_selections: Dict[str, int] = {}
    fold_mi_scores: Dict[str, List[float]] = {}
    fold_tree_importances: Dict[str, List[float]] = {}

    for fold_info in kfold_splits:
        fold_idx = fold_info.get("fold", 0)
        train_idx = fold_info["train_indices"]

        train_df = df.iloc[train_idx].copy()
        y_train = y[train_idx]

        # 1. Fit Preprocessor Strictly on Training Fold
        pipeline, _, _ = build_full_pipeline(
            train_df,
            scale_numeric=scale_numeric,
            exclude_leakage=exclude_leakage
        )
        pipeline.fit(train_df, y_train)

        # Extract transformed training matrix and feature names
        preproc = pipeline.named_steps["preprocessor"]
        corr_filter = pipeline.named_steps["corr_filter"]

        X_pre = preproc.transform(train_df)
        X_trans = corr_filter.transform(X_pre)

        # Get feature names
        try:
            feat_names = preproc.get_feature_names_out()
            surviving_names = corr_filter.get_feature_names_out(feat_names)
        except Exception:
            surviving_names = [f"f_{i}" for i in range(X_trans.shape[1])]

        # Clean prefix names (e.g. num__url_length -> url_length)
        clean_names = [
            n.replace("num__", "").replace("cat__", "") for n in surviving_names
        ]

        # 2. Mutual Information on Training Fold
        mi = mutual_info_classif(X_trans, y_train, random_state=SEED)

        # 3. Random Forest Gini Importance on Training Fold
        rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            random_state=SEED,
            n_jobs=-1
        )
        rf.fit(X_trans, y_train)
        rf_imp = rf.feature_importances_

        # Normalize metrics to 0-1 range for combined ranking
        mi_norm = mi / (np.max(mi) + 1e-9)
        rf_norm = rf_imp / (np.max(rf_imp) + 1e-9)
        combined_score = 0.5 * mi_norm + 0.5 * rf_norm

        top_indices = np.argsort(combined_score)[::-1][:top_k_per_fold]
        selected_in_fold = set()

        for idx in top_indices:
            fname = clean_names[idx]
            selected_in_fold.add(fname)
            fold_feature_selections[fname] = fold_feature_selections.get(fname, 0) + 1

        for i, fname in enumerate(clean_names):
            fold_mi_scores.setdefault(fname, []).append(float(mi[i]))
            fold_tree_importances.setdefault(fname, []).append(float(rf_imp[i]))

        logger.info(f"Fold {fold_idx}: Evaluated {len(clean_names)} features, selected Top {len(selected_in_fold)}")

    # 4. Consensus Ranking
    all_evaluated_features = sorted(list(fold_mi_scores.keys()))
    summary_rows = []

    for fname in all_evaluated_features:
        mean_mi = float(np.mean(fold_mi_scores.get(fname, [0.0])))
        mean_rf = float(np.mean(fold_tree_importances.get(fname, [0.0])))
        freq = fold_feature_selections.get(fname, 0)
        is_selected = freq >= min_fold_consensus

        # Determine feature group
        group = "other"
        for grp in ["url", "dom", "ssl", "cnt"]:
            if fname.startswith(f"{grp}_") or f"_{grp}_" in fname:
                group = grp
                break

        summary_rows.append({
            "feature": fname,
            "group": group,
            "mean_mutual_info": round(mean_mi, 5),
            "mean_rf_importance": round(mean_rf, 5),
            "fold_frequency": freq,
            "selected_stable": is_selected,
        })

    ranking_df = pd.DataFrame(summary_rows)
    ranking_df = ranking_df.sort_values(by=["fold_frequency", "mean_rf_importance"], ascending=[False, False]).reset_index(drop=True)

    selected_features = ranking_df[ranking_df["selected_stable"]]["feature"].tolist()
    logger.info(
        f"Consensus Feature Selection: Retained {len(selected_features)} stable features "
        f"(>= {min_fold_consensus}/{n_folds} folds)."
    )

    return ranking_df, selected_features


def save_feature_selection_results(
    ranking_df: pd.DataFrame,
    selected_features: List[str],
    csv_path: Path = FEATURE_SELECTION_CSV,
    md_path: Path = FEATURE_SELECTION_MD,
    json_path: Path = SELECTED_FEATURES_JSON,
) -> None:
    """
    Serializes feature selection metrics to CSV, Markdown report, and JSON list.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Save CSV
    ranking_df.to_csv(csv_path, index=False)

    # 2. Save JSON
    json_data = {
        "selected_features": selected_features,
        "selected_count": len(selected_features),
        "total_evaluated_count": len(ranking_df),
        "selection_rule": "Present in >= 4 of 5 training folds via Mutual Info and RF Gini importance",
    }
    with open(json_path, mode="w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2)

    # 3. Save Markdown Report
    lines = [
        "# Stable Feature Selection Audit Report",
        "",
        f"**Selection Strategy:** 5-Fold Cross-Validation Mutual Information + Random Forest Importance  ",
        r"**Consensus Rule:** Selected in $\ge 4$ of 5 folds  ",
        f"**Selected Features Count:** {len(selected_features)} / {len(ranking_df)}  ",
        "",
        "---",
        "",
        "## 1. Selected Features Summary by Modality",
        "",
        "| Modality | Group Prefix | Selected Count | Key Retained Indicators |",
        "|:---|:---:|:---:|:---|",
    ]

    for grp, title in [("url", "URL Lexical"), ("dom", "Host & DNS"), ("ssl", "SSL/TLS"), ("cnt", "HTML DOM Content")]:
        cnt = sum(1 for f in selected_features if f.startswith(f"{grp}_") or f"_{grp}_" in f)
        top_examples = [f for f in selected_features if f.startswith(f"{grp}_")][:3]
        examples_str = ", ".join(f"`{e}`" for e in top_examples) if top_examples else "None"
        lines.append(f"| {title} | `{grp}_` | {cnt} | {examples_str} |")

    lines.extend([
        "",
        "---",
        "",
        "## 2. Top Ranked Features (Consensus Ranking)",
        "",
        "| Rank | Feature Name | Group | Mean Mutual Info | Mean RF Importance | Fold Frequency | Retained? |",
        "|:---:|:---|:---:|:---:|:---:|:---:|:---:|",
    ])

    for idx, row in ranking_df.head(30).iterrows():
        retained = "Yes" if row["selected_stable"] else "No"
        lines.append(
            f"| {idx+1} | `{row['feature']}` | `{row['group']}` | {row['mean_mutual_info']} | "
            f"{row['mean_rf_importance']} | {row['fold_frequency']}/5 | **{retained}** |"
        )

    md_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Feature selection results saved to {csv_path}, {md_path}, and {json_path}")
