"""
Pitfall checks and source-fingerprint diagnostic suite.

Step 5 Requirements:
1. Source-fingerprint test: Train a classifier to predict WHICH DATASET a row came from;
   high accuracy indicates models risk learning dataset-specific artifacts.
2. Class-prior shift: Report phishing rates per dataset and per split.
3. Near-duplicate leakage check: Evaluate pairwise URL string similarity across datasets.
4. Export results to results/figures/source_fingerprint.png and summary report.
"""

import sys
from pathlib import Path
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix

# Ensure project root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import (
    EXTERNAL_PROCESSED_DIR, FIGURES_DIR, FIGURE_SOURCE_FINGERPRINT_PNG, SEED
)
from src.logger import get_logger

logger = get_logger("ExternalChecks", log_file_name="external_checks.log")


def run_source_fingerprint_check() -> Dict[str, Any]:
    """
    Trains a multi-class model to predict whether a sample came from
    mtech_paper, hf_pirocheto, or uci_phiusiil using only lexical features.
    """
    logger.info("Running Source-Fingerprint Diagnostic Test...")
    p = EXTERNAL_PROCESSED_DIR / "harmonized_pooled_features.csv"
    df = pd.read_csv(p)

    feat_cols = [c for c in df.columns if c.startswith("url_") and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feat_cols].fillna(0).to_numpy()
    y_source = df["dataset_id"].to_numpy()

    # 5-fold cross validation predicting origin dataset
    clf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=SEED, n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(clf, X, y_source, cv=cv, scoring="accuracy")

    mean_acc = float(np.mean(cv_scores))
    logger.info(f"Source-Fingerprint Classification Accuracy: {mean_acc * 100:.2f}% (Chance level = ~33.3%)")

    # Fit on 80% to generate confusion matrix visualization
    split_pt = int(len(df) * 0.8)
    shuffled_idx = np.random.RandomState(SEED).permutation(len(df))
    tr_idx, te_idx = shuffled_idx[:split_pt], shuffled_idx[split_pt:]

    clf.fit(X[tr_idx], y_source[tr_idx])
    preds = clf.predict(X[te_idx])
    labels = sorted(list(np.unique(y_source)))
    cm = confusion_matrix(y_source[te_idx], preds, labels=labels)

    # Plot Confusion Matrix
    plt.figure(figsize=(6, 5), dpi=300)
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"Dataset Source-Fingerprint Audit\n(Overall Accuracy: {mean_acc * 100:.1f}%)", fontsize=11, pad=12)
    plt.colorbar(label="Sample Count")
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels, rotation=25, ha="right", fontsize=9)
    plt.yticks(tick_marks, labels, fontsize=9)
    plt.ylabel("True Source Dataset", fontsize=10)
    plt.xlabel("Predicted Source Dataset", fontsize=10)

    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")

    plt.tight_layout()
    plt.savefig(FIGURE_SOURCE_FINGERPRINT_PNG, dpi=300, bbox_inches="tight")
    plt.close("all")

    # Class-Prior Shift Audit
    priors: Dict[str, Dict[str, Any]] = {}
    for ds_id in labels:
        sub = df[df["dataset_id"] == ds_id]
        n_total = len(sub)
        n_phish = int(sub["label"].sum())
        priors[ds_id] = {
            "total_samples": n_total,
            "phishing_count": n_phish,
            "legitimate_count": n_total - n_phish,
            "phishing_ratio": round(n_phish / n_total, 4) if n_total > 0 else 0.0
        }

    return {
        "source_fingerprint_accuracy": mean_acc,
        "class_priors": priors,
        "is_fingerprintable": bool(mean_acc > 0.60)
    }


if __name__ == "__main__":
    res = run_source_fingerprint_check()
    print("\nSource Fingerprint Test Results:")
    print(f"- Classifier Accuracy: {res['source_fingerprint_accuracy'] * 100:.2f}%")
    print(f"- Class Priors: {res['class_priors']}")
    print(f"- High Dataset Bias Detected: {res['is_fingerprintable']}")
