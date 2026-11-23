"""
Evaluation metrics and inference profiling module for Phishing Detection Framework.

Computes comprehensive classification metrics:
- Accuracy, Precision, Recall, F1
- ROC-AUC, PR-AUC (Average Precision)
- False Positive Rate (FPR), False Negative Rate (FNR)
- 2x2 Confusion Matrix [[TN, FP], [FN, TP]]

Also measures inference latency per URL (model prediction only vs. total pipeline).
"""

import time
from typing import Dict, Any, List, Union, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)


def evaluate(
    y_true: Union[np.ndarray, List[int]],
    y_prob: Union[np.ndarray, List[float]],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """
    Evaluates binary classification performance given true labels and predicted probabilities.

    Args:
        y_true: Ground truth binary labels (0 = legitimate, 1 = phishing).
        y_prob: Predicted probability of the positive class (phishing).
        threshold: Classification decision boundary (default 0.5).

    Returns:
        Dictionary containing all evaluation metrics and confusion matrix.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    if len(y_true_arr) != len(y_prob_arr):
        raise ValueError(
            f"Dimension mismatch: y_true has {len(y_true_arr)} elements, "
            f"y_prob has {len(y_prob_arr)} elements."
        )

    # Apply decision threshold
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    # Confusion matrix extraction: [[TN, FP], [FN, TP]]
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    # Rate calculations
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # Primary classification metrics
    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    prec = float(precision_score(y_true_arr, y_pred_arr, zero_division=0))
    rec = float(recall_score(y_true_arr, y_pred_arr, zero_division=0))
    f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))

    # Area under curves (requires at least two distinct classes in ground truth)
    unique_classes = np.unique(y_true_arr)
    if len(unique_classes) > 1:
        try:
            roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
        except Exception:
            roc_auc = float("nan")

        try:
            pr_auc = float(average_precision_score(y_true_arr, y_prob_arr))
        except Exception:
            pr_auc = float("nan")
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    return {
        "accuracy": round(acc, 5),
        "precision": round(prec, 5),
        "recall": round(rec, 5),
        "f1": round(f1, 5),
        "roc_auc": round(roc_auc, 5) if not np.isnan(roc_auc) else None,
        "pr_auc": round(pr_auc, 5) if not np.isnan(pr_auc) else None,
        "false_positive_rate": round(fpr, 5),
        "false_negative_rate": round(fnr, 5),
        "confusion_matrix": cm.tolist(),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def measure_inference_time_per_url(
    model: Any,
    X: Union[np.ndarray, Any],
    n_iterations: int = 50,
    pipeline_extraction_time_ms: float = 0.0,
) -> Dict[str, float]:
    """
    Measures per-URL inference latency in milliseconds across multiple repeated runs.

    Args:
        model: Trained estimator with predict_proba or predict.
        X: Feature matrix input for latency testing (e.g. single sample or batch).
        n_iterations: Repetitions to average inference execution.
        pipeline_extraction_time_ms: Extraction latency from feature extraction stage.

    Returns:
        Dictionary with model latency, feature extraction latency, and total latency in ms.
    """
    n_samples = len(X) if hasattr(X, "__len__") else 1
    if n_samples == 0:
        return {
            "model_latency_ms_per_url": 0.0,
            "pipeline_extraction_time_ms": pipeline_extraction_time_ms,
            "total_latency_ms_per_url": pipeline_extraction_time_ms,
        }

    # Warmup
    if hasattr(model, "predict_proba"):
        _ = model.predict_proba(X)
    elif hasattr(model, "predict"):
        _ = model.predict(X)

    # Benchmark prediction latency
    t0 = time.perf_counter()
    for _ in range(n_iterations):
        if hasattr(model, "predict_proba"):
            _ = model.predict_proba(X)
        elif hasattr(model, "predict"):
            _ = model.predict(X)
    t1 = time.perf_counter()

    elapsed_total_ms = (t1 - t0) * 1000.0
    model_latency_ms = elapsed_total_ms / (n_iterations * n_samples)
    total_latency_ms = model_latency_ms + pipeline_extraction_time_ms

    return {
        "model_latency_ms_per_url": round(model_latency_ms, 4),
        "pipeline_extraction_time_ms": round(pipeline_extraction_time_ms, 4),
        "total_latency_ms_per_url": round(total_latency_ms, 4),
    }
