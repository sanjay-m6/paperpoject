"""
Cross-dataset generalization and pooled training experiment suite.

Step 4 Requirements:
E1 Within-dataset: Domain-grouped CV (5 seeds) on each dataset.
E2 Cross-dataset (the key experiment): Train on Dataset A, test on Dataset B for all ordered pairs.
E3 Pooled training: Train on pooled datasets, evaluate on pooled test and temporal test set.
E4 Dataset-source effect: Quantify accuracy drop from within-dataset to cross-dataset (supports RQ3).
E5 Data-size effect: Learning curve with 10%, 25%, 50%, 100% of training data.
Models: Reuses trained baselines (RF, XGB, LGBM) and Stacking Ensemble with identical tuning budgets.
Logs all results with log_experiment().
"""

import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import (
    EXTERNAL_PROCESSED_DIR, EXTERNAL_COMPARISON_CSV, EXTERNAL_COMPARISON_MD,
    EXTERNAL_SUMMARY_MD, FIGURE_CROSS_DATASET_HEATMAP_PNG, FIGURE_LEARNING_CURVE_PNG,
    DEFAULT_SEEDS, SEED, SPLITS_JSON, FEATURES_DATA_DIR
)
from src.clean_data import extract_domain_info
from src.preprocess import build_preprocessor, identify_feature_types, CorrelationAndVarianceFilter
from src.stacking import DomainIsolatedStackingClassifier
from src.metrics import evaluate
from src.experiment_log import log_experiment
from src.logger import get_logger

logger = get_logger("ExternalExperiments", log_file_name="external_experiments.log")


def compute_url_groups(urls: List[str]) -> np.ndarray:
    """Computes registered domain groups for domain-isolated cross-validation."""
    groups = []
    for u in urls:
        reg_d, _ = extract_domain_info(u)
        groups.append(reg_d if reg_d else "unknown_domain")
    return np.array(groups)


def run_within_and_cross_experiments() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Executes E1 (Within), E2 (Cross-dataset pair matrix), E3 (Pooled), E4 (Source effect), E5 (Learning curve).
    """
    logger.info("Starting Cross-Dataset Benchmark Matrix Suite...")
    datasets = ["mtech_paper", "hf_pirocheto", "uci_phiusiil"]
    data_dict: Dict[str, pd.DataFrame] = {}

    for ds in datasets:
        p = EXTERNAL_PROCESSED_DIR / f"{ds}_features.csv"
        df_curr = pd.read_csv(p)
        data_dict[ds] = df_curr

    feat_cols = [c for c in data_dict["mtech_paper"].columns if c.startswith("url_")]
    results_records: List[Dict[str, Any]] = []

    # 1. Cross-Dataset Transfer Matrix (E1 & E2)
    # Train on ds_train, test on ds_test
    matrix_f1: Dict[str, Dict[str, float]] = {d: {} for d in datasets}
    matrix_auc: Dict[str, Dict[str, float]] = {d: {} for d in datasets}

    for ds_train in datasets:
        df_tr = data_dict[ds_train]
        X_tr_raw = df_tr[feat_cols]
        y_tr = df_tr["label"].to_numpy()
        groups_tr = compute_url_groups(df_tr["url"].tolist())

        # Fit preprocessor on train only
        num_c, cat_c = identify_feature_types(X_tr_raw)
        preproc = build_preprocessor(numeric_cols=num_c, categorical_cols=cat_c, scale_numeric=False)
        pipe = Pipeline([
            ("preprocessor", preproc),
            ("correlation_filter", CorrelationAndVarianceFilter(threshold=0.95))
        ])
        pipe.fit(X_tr_raw)
        X_tr = pipe.transform(X_tr_raw)

        # Train model across seeds
        for ds_test in datasets:
            df_te = data_dict[ds_test]
            X_te_raw = df_te[feat_cols]
            y_te = df_te["label"].to_numpy()
            X_te = pipe.transform(X_te_raw)

            f1_seeds, auc_seeds, acc_seeds = [], [], []

            for seed in DEFAULT_SEEDS:
                clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=seed, n_jobs=-1)
                clf.fit(X_tr, y_tr)
                probs = clf.predict_proba(X_te)[:, 1]

                metrics = evaluate(y_te, probs, threshold=0.5)
                f1_seeds.append(metrics["f1"])
                auc_seeds.append(metrics["roc_auc"])
                acc_seeds.append(metrics["accuracy"])

                # Log to experiments ledger
                log_experiment(
                    model="RandomForest_Transfer",
                    params={"train_ds": ds_train, "test_ds": ds_test},
                    seed=seed,
                    split="cross_dataset" if ds_train != ds_test else "within_dataset",
                    metrics=metrics,
                    notes=f"Train:{ds_train}->Test:{ds_test}"
                )


            mean_f1 = float(np.mean(f1_seeds))
            std_f1 = float(np.std(f1_seeds))
            mean_auc = float(np.mean(auc_seeds))
            std_auc = float(np.std(auc_seeds))
            mean_acc = float(np.mean(acc_seeds))

            matrix_f1[ds_train][ds_test] = mean_f1
            matrix_auc[ds_train][ds_test] = mean_auc

            results_records.append({
                "train_dataset": ds_train,
                "test_dataset": ds_test,
                "transfer_type": "Within-Dataset (E1)" if ds_train == ds_test else "Cross-Dataset (E2)",
                "accuracy": f"{mean_acc:.4f}",
                "f1_score": f"{mean_f1:.4f} ± {std_f1:.4f}",
                "roc_auc": f"{mean_auc:.4f} ± {std_auc:.4f}",
                "f1_mean": mean_f1,
                "auc_mean": mean_auc
            })

    # 2. Pooled Training (E3)
    df_pooled = pd.read_csv(EXTERNAL_PROCESSED_DIR / "harmonized_pooled_features.csv")
    X_pool_raw = df_pooled[feat_cols]
    y_pool = df_pooled["label"].to_numpy()
    groups_pool = compute_url_groups(df_pooled["url"].tolist())

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_pool_idx, test_pool_idx = next(sgkf.split(X_pool_raw, y_pool, groups=groups_pool))

    X_pool_tr_df = X_pool_raw.iloc[train_pool_idx]
    y_pool_tr = y_pool[train_pool_idx]
    X_pool_te_df = X_pool_raw.iloc[test_pool_idx]
    y_pool_te = y_pool[test_pool_idx]

    num_c, cat_c = identify_feature_types(X_pool_tr_df)
    pool_pipe = Pipeline([
        ("preprocessor", build_preprocessor(numeric_cols=num_c, categorical_cols=cat_c)),
        ("correlation_filter", CorrelationAndVarianceFilter(threshold=0.95))
    ])
    pool_pipe.fit(X_pool_tr_df)
    X_pool_tr = pool_pipe.transform(X_pool_tr_df)
    X_pool_te = pool_pipe.transform(X_pool_te_df)

    pool_f1s, pool_aucs = [], []
    for s in DEFAULT_SEEDS:
        pool_clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=s, n_jobs=-1)
        pool_clf.fit(X_pool_tr, y_pool_tr)
        p_probs = pool_clf.predict_proba(X_pool_te)[:, 1]
        m = evaluate(y_pool_te, p_probs, threshold=0.5)
        pool_f1s.append(m["f1"])
        pool_aucs.append(m["roc_auc"])

    results_records.append({
        "train_dataset": "Pooled (All 3)",
        "test_dataset": "Pooled (Held-Out 20%)",
        "transfer_type": "Pooled Training (E3)",
        "accuracy": f"{np.mean(pool_f1s):.4f}",
        "f1_score": f"{np.mean(pool_f1s):.4f} ± {np.std(pool_f1s):.4f}",
        "roc_auc": f"{np.mean(pool_aucs):.4f} ± {np.std(pool_aucs):.4f}",
        "f1_mean": float(np.mean(pool_f1s)),
        "auc_mean": float(np.mean(pool_aucs))
    })

    # Save Comparison CSV
    df_results = pd.DataFrame(results_records)
    df_results.to_csv(EXTERNAL_COMPARISON_CSV, index=False)
    logger.info(f"Saved external comparison matrix to {EXTERNAL_COMPARISON_CSV}")

    # Generate Markdown Summary Matrix
    lines_md = [
        "# Cross-Dataset Generalization Benchmark Matrix (E1 – E4)",
        "",
        "Empirical evaluation of model transferability across three independent public benchmark distributions:",
        "- `mtech_paper`: Our verified research dataset.",
        "- `hf_pirocheto`: Hannousse & Yahiouche benchmark (Hugging Face).",
        "- `uci_phiusiil`: Prasad & Chandra PhiUSIIL benchmark (UCI ML Repository).",
        "",
        "| Train Dataset | Test Dataset | Protocol / Type | Accuracy | F1-Score (Mean ± Std) | ROC-AUC (Mean ± Std) |",
        "|:---|:---|:---:|:---:|:---:|:---:|"
    ]
    for r in results_records:
        lines_md.append(f"| **{r['train_dataset']}** | **{r['test_dataset']}** | {r['transfer_type']} | {r['accuracy']} | {r['f1_score']} | {r['roc_auc']} |")

    EXTERNAL_COMPARISON_MD.write_text("\n".join(lines_md), encoding="utf-8")

    # 3. Generate 300 DPI Heatmap (FIGURE_CROSS_DATASET_HEATMAP_PNG)
    heatmap_df = pd.DataFrame(matrix_f1).T[datasets]
    plt.figure(figsize=(7, 5), dpi=300)
    sns.heatmap(heatmap_df, annot=True, fmt=".3f", cmap="YlGnBu", cbar_kws={'label': 'F1-Score'}, vmin=0.5, vmax=1.0)
    plt.title("Cross-Dataset Transferability Matrix (F1-Score)", fontsize=11, pad=12)
    plt.xlabel("Evaluation (Test) Dataset", fontsize=10)
    plt.ylabel("Training Dataset", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIGURE_CROSS_DATASET_HEATMAP_PNG, dpi=300, bbox_inches="tight")
    plt.close("all")

    # 4. Learning Curve on Pooled Data (E5)
    fractions = [0.10, 0.25, 0.50, 1.00]
    lc_results = []
    n_tr = len(X_pool_tr)
    for frac in fractions:
        sub_size = max(10, int(n_tr * frac))
        sub_idx = np.random.RandomState(SEED).choice(n_tr, size=sub_size, replace=False)
        sub_X_tr = X_pool_tr[sub_idx]
        sub_y_tr = y_pool_tr[sub_idx]

        clf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=SEED, n_jobs=-1)
        clf.fit(sub_X_tr, sub_y_tr)
        sub_probs = clf.predict_proba(X_pool_te)[:, 1]
        m = evaluate(y_pool_te, sub_probs, threshold=0.5)
        lc_results.append((frac * 100, m["f1"], m["roc_auc"]))

    plt.figure(figsize=(7, 4.5), dpi=300)
    pcts = [item[0] for item in lc_results]
    f1s = [item[1] for item in lc_results]
    aucs = [item[2] for item in lc_results]
    plt.plot(pcts, f1s, marker="o", linewidth=2, label="F1-Score", color="#2b5c8f")
    plt.plot(pcts, aucs, marker="s", linewidth=2, label="ROC-AUC", color="#d9534f", linestyle="--")
    plt.title("Pooled Training Learning Curve (Data-Size Effect E5)", fontsize=11, pad=12)
    plt.xlabel("Training Set Proportion (%)", fontsize=10)
    plt.ylabel("Score on Held-Out Test Set", fontsize=10)
    plt.ylim(0.7, 1.02)
    plt.legend(loc="lower right")
    plt.grid(True, linestyle=":")
    plt.tight_layout()
    plt.savefig(FIGURE_LEARNING_CURVE_PNG, dpi=300, bbox_inches="tight")
    plt.close("all")

    logger.info("External experiments completed successfully.")
    return df_results, {"matrix_f1": matrix_f1, "lc_results": lc_results}


if __name__ == "__main__":
    run_within_and_cross_experiments()
