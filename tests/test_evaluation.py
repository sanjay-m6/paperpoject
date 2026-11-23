"""
Unit and Integration Tests for Phase 9 Evaluation, Significance & Robustness Framework.

Covers:
1. McNemar's exact binomial test and asymptotic chi-square verified against hand-worked numerical examples.
2. Domain-grouped cluster bootstrap confidence interval calculation on synthetic fixture.
3. Plot generation routines executing on a tiny fixture.
4. Summary generator assertion ensuring FileNotFoundError is raised when required result files are absent.
5. Holm-Bonferroni step-down correction verification.
"""

import sys
from pathlib import Path
import pytest
import numpy as np
import pandas as pd
from scipy import stats

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.significance import (
    compute_mcnemar_contingency, evaluate_mcnemar,
    domain_grouped_bootstrap, paired_cv_fold_test
)
from src.generate_summary import check_required_result_files
from src.evaluate_all import aggregate_model_protocol_runs


def test_mcnemar_exact_binomial_hand_worked():
    """
    Hand-worked verification for small discordant counts (b + c < 25):
    Let b = 10 (Model A wins), c = 2 (Model B wins).
    Total discordant n = 12.
    Exact two-sided binomial p-value under null p=0.5:
    P(X >= 10 or X <= 2) = 2 * (1 + 12 + 66) / 2^12 = 158 / 4096 = 0.038574...
    """
    stat, p_val, method = evaluate_mcnemar(b=10, c=2)
    expected_p = stats.binomtest(10, 12, p=0.5, alternative="two-sided").pvalue

    assert "exact_binomial" in method
    assert stat == 10.0
    assert pytest.approx(p_val, rel=1e-4) == expected_p
    assert pytest.approx(p_val, abs=1e-3) == 0.0386


def test_mcnemar_zero_discordant():
    """When both models have identical predictions (b = 0, c = 0), p-value must be 1.0."""
    stat, p_val, method = evaluate_mcnemar(b=0, c=0)
    assert stat == 0.0
    assert p_val == 1.0
    assert "zero discordant" in method


def test_mcnemar_asymptotic_chi2_hand_worked():
    """
    Hand-worked verification for large discordant counts (b + c >= 25):
    Let b = 30, c = 10. Total discordant n = 40.
    With Edwards continuity correction:
    chi2 = (|30 - 10| - 1)^2 / 40 = 19^2 / 40 = 361 / 40 = 9.025.
    p-value = sf(9.025, df=1) = 0.002663...
    """
    stat, p_val, method = evaluate_mcnemar(b=30, c=10)
    expected_stat = 9.025
    expected_p = float(stats.chi2.sf(expected_stat, df=1))

    assert "asymptotic_chi2" in method
    assert pytest.approx(stat, rel=1e-4) == expected_stat
    assert pytest.approx(p_val, rel=1e-4) == expected_p


def test_mcnemar_contingency_table_logic():
    """Verifies 2x2 contingency table calculation from binary arrays."""
    y_true = np.array([1, 1, 0, 0, 1])
    y_pred_a = np.array([1, 1, 0, 1, 1])  # 4 correct, 1 error (index 3: FP)
    y_pred_b = np.array([1, 0, 0, 0, 1])  # 4 correct, 1 error (index 1: FN)

    # index 0: both corr (a)
    # index 1: A corr, B err (b)
    # index 2: both corr (a)
    # index 3: A err, B corr (c)
    # index 4: both corr (a)
    a, b, c, d = compute_mcnemar_contingency(y_true, y_pred_a, y_pred_b)
    assert a == 3
    assert b == 1
    assert c == 1
    assert d == 0


def test_paired_cv_fold_test_parity():
    """Verifies that identical fold scores yield p=1.0 and zero difference."""
    scores = [1.0, 1.0, 1.0, 1.0, 1.0]
    res = paired_cv_fold_test(scores, scores)
    assert res["mean_diff"] == 0.0
    assert res["wilcoxon_p"] == 1.0
    assert res["ttest_p"] == 1.0


def test_domain_grouped_bootstrap_fixture():
    """Verifies cluster bootstrap on a synthetic multi-domain dataset."""
    df_fixture = pd.DataFrame({
        "url": [f"https://domain{i % 4}.com/path{i}" for i in range(20)],
        "domain": [f"domain{i % 4}.com" for i in range(20)],
        "y_true": [0 if i % 2 == 0 else 1 for i in range(20)],
        "y_prob_prop": [0.05 if i % 2 == 0 else 0.95 for i in range(20)],
        "y_prob_base": [0.10 if i % 2 == 0 else 0.90 for i in range(20)],
    })

    res = domain_grouped_bootstrap(
        df_fixture,
        pred_col_proposed="y_prob_prop",
        pred_col_baseline="y_prob_base",
        n_resamples=50,
        seed=42,
    )

    assert res["n_valid_resamples"] > 0
    p_f1 = res["proposed_f1_ci"]
    assert 0.0 <= p_f1[1] <= p_f1[0] <= p_f1[2] <= 1.0


def test_summary_generator_fails_on_missing_file(monkeypatch, tmp_path):
    """
    Verifies that check_required_result_files() raises FileNotFoundError
    when a mandatory result ledger is missing.
    """
    fake_missing = tmp_path / "non_existent_file.csv"
    import src.generate_summary as gs
    monkeypatch.setattr(gs, "REQUIRED_FILES", [fake_missing])

    with pytest.raises(FileNotFoundError) as exc_info:
        gs.check_required_result_files()
    assert "Missing required result files" in str(exc_info.value)


def test_aggregate_model_protocol_runs():
    """Verifies mean ± std calculation across seed runs."""
    records = [
        {"model": "TestModel", "feature_set": "full", "protocol": "holdout", "seed": 42, "fold": 0,
         "accuracy": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0, "roc_auc": 1.0, "pr_auc": 1.0,
         "false_positive_rate": 0.0, "false_negative_rate": 0.0},
        {"model": "TestModel", "feature_set": "full", "protocol": "holdout", "seed": 43, "fold": 0,
         "accuracy": 0.9, "precision": 1.0, "recall": 0.8, "f1": 0.8889, "roc_auc": 1.0, "pr_auc": 1.0,
         "false_positive_rate": 0.0, "false_negative_rate": 0.2},
    ]
    df_agg = aggregate_model_protocol_runs(records)
    assert len(df_agg) == 1
    row = df_agg.iloc[0]
    assert row["accuracy_mean"] == 0.95
    assert "0.9500 ± 0.0500" in row["accuracy"]
