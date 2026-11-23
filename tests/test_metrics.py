"""
Unit tests for evaluation metrics and inference timing.

Tests:
1. Exact numerical alignment against hand-computed ground truth values.
2. Dynamic decision thresholding verification.
3. Confusion matrix components (TP, FP, TN, FN, FPR, FNR).
4. Edge case handling (single-class labels).
5. Inference latency profiling helper.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.metrics import evaluate, measure_inference_time_per_url


def test_hand_computed_metrics():
    """Verifies metrics against exact hand-computed values on a 5-sample case."""
    y_true = [0, 0, 1, 1, 1]
    y_prob = [0.1, 0.4, 0.35, 0.8, 0.9]

    # At threshold 0.5:
    # y_pred = [0, 0, 0, 1, 1]
    # TP: 2 (samples 3, 4)
    # FP: 0
    # TN: 2 (samples 0, 1)
    # FN: 1 (sample 2)
    # Accuracy = 4 / 5 = 0.80000
    # Precision = 2 / (2 + 0) = 1.00000
    # Recall = 2 / (2 + 1) = 0.66667
    # F1 = 2 * (1.0 * 2/3) / (1.0 + 2/3) = 0.80000
    # FPR = 0 / 2 = 0.00000
    # FNR = 1 / 3 = 0.33333

    res = evaluate(y_true, y_prob, threshold=0.5)

    assert res["tp"] == 2
    assert res["fp"] == 0
    assert res["tn"] == 2
    assert res["fn"] == 1
    assert abs(res["accuracy"] - 0.8) < 1e-4
    assert abs(res["precision"] - 1.0) < 1e-4
    assert abs(res["recall"] - (2.0 / 3.0)) < 1e-4
    assert abs(res["f1"] - 0.8) < 1e-4
    assert abs(res["false_positive_rate"] - 0.0) < 1e-4
    assert abs(res["false_negative_rate"] - (1.0 / 3.0)) < 1e-4
    assert res["confusion_matrix"] == [[2, 0], [1, 2]]
    print("[PASS] Hand-computed metrics verified at threshold 0.5.")


def test_threshold_shift():
    """Verifies that changing decision threshold updates predictions and metrics accordingly."""
    y_true = [0, 0, 1, 1, 1]
    y_prob = [0.1, 0.4, 0.35, 0.8, 0.9]

    # At threshold 0.3:
    # y_pred = [0, 1, 1, 1, 1]
    # TP = 3, FP = 1, TN = 1, FN = 0
    # Accuracy = 4/5 = 0.8
    # Precision = 3/4 = 0.75
    # Recall = 3/3 = 1.0
    # F1 = 2 * (0.75 * 1.0) / (0.75 + 1.0) = 0.85714
    # FPR = 1/2 = 0.5
    # FNR = 0/3 = 0.0
    res = evaluate(y_true, y_prob, threshold=0.3)

    assert res["tp"] == 3
    assert res["fp"] == 1
    assert res["tn"] == 1
    assert res["fn"] == 0
    assert abs(res["precision"] - 0.75) < 1e-4
    assert abs(res["recall"] - 1.0) < 1e-4
    assert abs(res["f1"] - (1.5 / 1.75)) < 1e-4
    assert abs(res["false_positive_rate"] - 0.5) < 1e-4
    assert abs(res["false_negative_rate"] - 0.0) < 1e-4
    print("[PASS] Threshold shift logic verified.")


def test_single_class_edge_case():
    """Verifies that evaluation does not crash when true labels contain only one class."""
    y_true = [0, 0, 0, 0]
    y_prob = [0.1, 0.2, 0.3, 0.4]

    res = evaluate(y_true, y_prob, threshold=0.5)
    assert res["roc_auc"] is None
    assert res["pr_auc"] is None
    assert res["accuracy"] == 1.0
    print("[PASS] Single class edge-case handling verified.")


def test_inference_time_profiler():
    """Verifies inference latency measurement function."""
    class DummyModel:
        def predict_proba(self, X):
            return np.zeros((len(X), 2))

    dummy_model = DummyModel()
    dummy_X = np.zeros((10, 5))

    timings = measure_inference_time_per_url(
        dummy_model, dummy_X, n_iterations=20, pipeline_extraction_time_ms=12.5
    )

    assert "model_latency_ms_per_url" in timings
    assert "pipeline_extraction_time_ms" in timings
    assert "total_latency_ms_per_url" in timings
    assert timings["pipeline_extraction_time_ms"] == 12.5
    assert timings["total_latency_ms_per_url"] >= 12.5
    print("[PASS] Inference latency profiler verified.")


def run_all_tests():
    print("[RUNNING] tests/test_metrics.py...")
    test_hand_computed_metrics()
    test_threshold_shift()
    test_single_class_edge_case()
    test_inference_time_profiler()
    print("[SUCCESS] All metrics unit tests passed.")


if __name__ == "__main__":
    run_all_tests()
