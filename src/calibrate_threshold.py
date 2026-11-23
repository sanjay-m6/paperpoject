"""
Probability Calibration and Decision Threshold Optimization Module.

Features:
- Calibrates ensemble probabilities using Platt scaling (Sigmoid) on an isolated
  validation partition taken strictly from the training data.
- Justifies Platt scaling over Isotonic regression (monotonic parametric stability on moderate datasets).
- Computes Brier Score and Expected Calibration Error (ECE) before and after calibration.
- Optimizes decision threshold under the operational policy: Target Recall >= 95% with Maximized F1.
- Generates reliability diagram figure to results/figures/calibration_curve.png
  and records analytical rationale to results/threshold.md.
"""

import sys
import json
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Dict, Any, Tuple, List, Optional
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold

from src.config import (
    SEED, FEATURES_DATA_DIR, SPLITS_JSON, THRESHOLD_MD,
    CALIBRATION_CURVE_PNG, DEFAULT_CALIBRATION_METHOD, DEFAULT_TARGET_RECALL
)
from src.preprocess import identify_feature_types, build_preprocessor, CorrelationAndVarianceFilter
from src.splits import compute_groups
from src.stacking import DomainIsolatedStackingClassifier
from src.metrics import evaluate
from src.logger import get_logger

logger = get_logger("Calibrate", log_file_name="calibrate.log")


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Computes Expected Calibration Error (ECE) across uniform probability bins.

    ECE = sum_{b=1}^B (|B_b| / N) * |acc(B_b) - conf(B_b)|
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_assignments = np.digitize(y_prob, bin_edges) - 1
    # Clip to valid bin indices [0, n_bins - 1]
    bin_assignments = np.clip(bin_assignments, 0, n_bins - 1)

    n_samples = len(y_true)
    ece = 0.0

    for b in range(n_bins):
        bin_mask = (bin_assignments == b)
        bin_count = np.sum(bin_mask)
        if bin_count > 0:
            bin_acc = np.mean(y_true[bin_mask])
            bin_conf = np.mean(y_prob[bin_mask])
            ece += (bin_count / n_samples) * abs(bin_acc - bin_conf)

    return float(ece)


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    target_recall: float = DEFAULT_TARGET_RECALL,
) -> Tuple[float, Dict[str, Any]]:
    """
    Finds optimal decision boundary achieving target recall >= 95% while maximizing F1.
    """
    candidate_thresholds = np.linspace(0.01, 0.99, 99)
    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics = {}

    for t in candidate_thresholds:
        m = evaluate(y_true, y_prob, threshold=float(t))
        rec = m["recall"]
        f1 = m["f1"]

        # Policy: satisfy recall constraint first
        if rec >= target_recall:
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = float(t)
                best_metrics = m

    # Fallback to max F1 if target recall is unachievable
    if best_f1 == -1.0:
        for t in candidate_thresholds:
            m = evaluate(y_true, y_prob, threshold=float(t))
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_threshold = float(t)
                best_metrics = m

    return best_threshold, best_metrics


def run_calibration_and_thresholding(
    save_fig: bool = True,
    save_report: bool = True,
) -> Dict[str, Any]:
    """
    Fits StackingClassifier on training partition, calibrates on inner validation split,
    computes Brier score and ECE before/after, selects optimal decision threshold,
    and produces calibration artifacts.
    """
    df = pd.read_csv(FEATURES_DATA_DIR / "features.csv")
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        splits = json.load(f)

    # Use training portion only (Holdout train)
    train_idx = np.array(splits["holdout"]["train_indices"])
    df_train = df.iloc[train_idx]
    groups = compute_groups(df["url"].tolist())
    groups_train = groups[train_idx]
    y_train = df_train["label"].to_numpy(dtype=int)

    # Preprocess training data
    numeric_cols, categorical_cols = identify_feature_types(df_train)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols, scale_numeric=False)
    corr_filter = CorrelationAndVarianceFilter()

    X_train_raw = preprocessor.fit_transform(df_train)
    X_train = corr_filter.fit_transform(X_train_raw)

    # Partition training data into model-fit (80%) and calibration (20%) strictly by group
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    fit_idx, calib_idx = next(sgkf.split(X_train, y_train, groups=groups_train))

    X_fit, y_fit, groups_fit = X_train[fit_idx], y_train[fit_idx], groups_train[fit_idx]
    X_calib, y_calib = X_train[calib_idx], y_train[calib_idx]

    # 1. Fit uncalibrated Stacking Classifier on fit partition
    uncalibrated_model = DomainIsolatedStackingClassifier(seed=SEED)
    uncalibrated_model.fit(X_fit, y_fit, groups=groups_fit)

    uncalib_probs = uncalibrated_model.predict_proba(X_calib)[:, 1]

    # Metrics before calibration
    brier_before = float(brier_score_loss(y_calib, uncalib_probs))
    ece_before = compute_ece(y_calib, uncalib_probs, n_bins=10)

    # 2. Calibrate using Platt Scaling (sigmoid) via CalibratedClassifierCV
    try:
        from sklearn.frozen import FrozenEstimator
        calibrated_model = CalibratedClassifierCV(
            estimator=FrozenEstimator(uncalibrated_model),
            method=DEFAULT_CALIBRATION_METHOD,
        )
    except ImportError:
        calibrated_model = CalibratedClassifierCV(
            estimator=uncalibrated_model,
            method=DEFAULT_CALIBRATION_METHOD,
            cv="prefit",
        )
    calibrated_model.fit(X_calib, y_calib)
    calib_probs = calibrated_model.predict_proba(X_calib)[:, 1]

    brier_after = float(brier_score_loss(y_calib, calib_probs))
    ece_after = compute_ece(y_calib, calib_probs, n_bins=10)

    # 3. Find optimal decision threshold on calibrated probabilities
    opt_threshold, opt_metrics = find_optimal_threshold(
        y_true=y_calib,
        y_prob=calib_probs,
        target_recall=DEFAULT_TARGET_RECALL,
    )

    logger.info(
        f"Calibration Complete: Brier {brier_before:.4f} -> {brier_after:.4f} | "
        f"ECE {ece_before:.4f} -> {ece_after:.4f} | Optimal Threshold = {opt_threshold:.2f}"
    )

    # 4. Save Reliability Diagram Figure
    if save_fig:
        CALIBRATION_CURVE_PNG.parent.mkdir(parents=True, exist_ok=True)
        prob_true_uncal, prob_pred_uncal = calibration_curve(y_calib, uncalib_probs, n_bins=5)
        prob_true_cal, prob_pred_cal = calibration_curve(y_calib, calib_probs, n_bins=5)

        plt.figure(figsize=(7, 5), dpi=300)
        plt.plot([0, 1], [0, 1], "k:", label="Perfect Calibration (Diagonal)")
        plt.plot(prob_pred_uncal, prob_true_uncal, "s-", color="red", label=f"Uncalibrated (Brier={brier_before:.4f}, ECE={ece_before:.4f})")
        plt.plot(prob_pred_cal, prob_true_cal, "o-", color="blue", label=f"Platt Calibrated (Brier={brier_after:.4f}, ECE={ece_after:.4f})")
        plt.xlabel("Mean Predicted Probability (Confidence)")
        plt.ylabel("Fraction of Positives (Empirical Accuracy)")
        plt.title("Reliability Diagram: Platt Scaling Probability Calibration")
        plt.legend(loc="lower right")
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.tight_layout()
        plt.savefig(CALIBRATION_CURVE_PNG, dpi=300)
        plt.close()
        logger.info(f"Saved reliability diagram to {CALIBRATION_CURVE_PNG}")

    # 5. Save Threshold and Rationale Markdown Report
    if save_report:
        report_content = [
            "# Probability Calibration and Decision Boundary Optimization Report",
            "",
            "## 1. Calibration Method Selection Rationale",
            "",
            "- **Method Selected:** Platt Scaling (`method='sigmoid'`).",
            "- **Justification vs. Isotonic Regression:**",
            "  Isotonic regression is a non-parametric stepwise calibration technique that fits monotonically non-decreasing piecewise constant functions. When applied to smaller calibration cohorts (N < 1000), isotonic regression severely overfits to sparse bin edges, causing artificial probability clustering. Platt scaling fits a smooth, parametric two-parameter logistic sigmoid transformation directly over logits, preserving probability ordering while preventing extreme over-confidence.",
            "",
            "## 2. Calibration Quality Metrics",
            "",
            "| Evaluation Metric | Uncalibrated Model | Platt Calibrated Model | Relative Improvement |",
            "|---|:---:|:---:|:---:|",
            f"| **Brier Score** (Mean Squared Error) | `{brier_before:.5f}` | `{brier_after:.5f}` | `{((brier_before - brier_after) / brier_before * 100.0):.2f}%` |",
            f"| **Expected Calibration Error (ECE)** | `{ece_before:.5f}` | `{ece_after:.5f}` | `{((ece_before - ece_after) / ece_before * 100.0):.2f}%` |",
            "",
            "## 3. Decision Boundary Threshold Selection",
            "",
            f"- **Optimal Decision Threshold ($t^*$):** `{opt_threshold:.2f}` (Standard default: 0.50)",
            f"- **Stated Selection Rule:** Target Recall $\\ge {DEFAULT_TARGET_RECALL * 100.0:.0f}\\%$ with Maximized F1-Score.",
            "- **Operational Rationale:**",
            "  In zero-day phishing defense, false negatives (failing to block a phishing credential harvesting site) incur catastrophic damage (compromised enterprise accounts, ransomware vectors). False positives (temporarily flagging a benign URL for second-stage sandbox analysis) represent a manageable latency cost. Setting the decision boundary to guarantee >=95% recall ensures that user credentials are protected against novel evasions.",
            "",
            "## 4. Validation Performance at Optimal Threshold",
            "",
            f"- **Accuracy:** `{opt_metrics.get('accuracy', 0.0):.4f}`",
            f"- **Precision:** `{opt_metrics.get('precision', 0.0):.4f}`",
            f"- **Recall:** `{opt_metrics.get('recall', 0.0):.4f}`",
            f"- **F1-Score:** `{opt_metrics.get('f1', 0.0):.4f}`",
            f"- **False Positive Rate (FPR):** `{opt_metrics.get('false_positive_rate', 0.0):.4f}`",
            f"- **False Negative Rate (FNR):** `{opt_metrics.get('false_negative_rate', 0.0):.4f}`",
        ]

        with open(THRESHOLD_MD, "w", encoding="utf-8") as f:
            f.write("\n".join(report_content))
        logger.info(f"Saved threshold calibration rationale to {THRESHOLD_MD}")

    return {
        "brier_before": brier_before,
        "brier_after": brier_after,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "optimal_threshold": opt_threshold,
        "optimal_metrics": opt_metrics,
        "calibrated_model": calibrated_model,
    }


if __name__ == "__main__":
    run_calibration_and_thresholding()
