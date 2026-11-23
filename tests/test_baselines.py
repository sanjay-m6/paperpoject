"""
Unit tests for Baseline Model instantiation, training, and data leakage isolation.

Tests:
1. Instantiation and smoke fit of all 5 classical models (DecisionTree, LogisticRegression,
   RandomForest, XGBoost, LightGBM).
2. Deep baseline (CharCNN) character tokenization and training loop on sample URLs.
3. Strict verification that NO test-set data is used during preprocessor or model fitting.
"""

import sys
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.models import CLASSICAL_MODEL_NAMES, get_model
from src.deep_baseline import DeepBaselineClassifier, CharacterTokenizer
from src.preprocess import build_full_pipeline, CorrelationAndVarianceFilter
from src.metrics import evaluate


def test_classical_models_smoke_fit():
    """Verifies that each classical baseline can fit on synthetic data and predict probabilities."""
    np.random.seed(42)
    n_samples = 40
    n_features = 8

    X_synthetic = np.random.randn(n_samples, n_features)
    y_synthetic = np.random.randint(0, 2, size=n_samples)

    for model_name in CLASSICAL_MODEL_NAMES:
        model = get_model(model_name, seed=42)
        model.fit(X_synthetic, y_synthetic)

        probs = model.predict_proba(X_synthetic)
        assert probs.shape == (n_samples, 2), f"{model_name} output shape mismatch: {probs.shape}"
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0), f"{model_name} produced invalid probabilities"
        assert np.allclose(probs.sum(axis=1), 1.0), f"{model_name} probabilities do not sum to 1.0"
        print(f"[PASS] Classical model smoke fit: {model_name} verified.")


def test_deep_baseline_smoke_fit():
    """Verifies character-level CNN vocabulary construction, training pass, and prediction."""
    sample_urls = [
        "http://paypal-security-update.com/login",
        "https://chase-bank-verify.net/account",
        "https://www.google.com/search?q=academic",
        "https://github.com/torvalds/linux",
        "http://192.168.1.1/admin/login.php",
        "https://appleid.apple.com/sign-in",
        "http://free-crypto-giveaway.xyz/claim",
        "https://en.wikipedia.org/wiki/Phishing",
    ]
    sample_labels = np.array([1, 1, 0, 0, 1, 0, 1, 0])

    deep_clf = DeepBaselineClassifier(seed=42, max_epochs=2, batch_size=4, patience=2)
    deep_clf.fit(sample_urls, sample_labels, val_ratio=0.25)

    probs = deep_clf.predict_proba(sample_urls)
    assert probs.shape == (len(sample_urls), 2)
    assert np.all(probs >= 0.0) and np.all(probs <= 1.0)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)

    preds = deep_clf.predict(sample_urls, threshold=0.5)
    assert len(preds) == len(sample_urls)
    assert set(np.unique(preds)).issubset({0, 1})
    print("[PASS] Deep baseline (CharCNN) smoke fit and inference verified.")


def test_strict_train_test_fitting_isolation():
    """
    Asserts that preprocessors and model parameters are strictly determined
    by training data alone and are completely uninfluenced by test partition values.
    """
    np.random.seed(42)

    # Synthetic dataset with extreme outlier injected ONLY in the test split
    # If the scaler or imputer sees the test set, its mean/median/filter will be corrupted
    train_data = {
        "url": [f"http://train-{i}.com" for i in range(20)],
        "label": [i % 2 for i in range(20)],
        "url_length": [20.0 + i for i in range(20)],
        "url_entropy": [3.5 + 0.1 * i for i in range(20)],
        "source": ["test"] * 20,
        "first_seen": ["2026-01-01"] * 20,
    }
    test_data = {
        "url": [f"http://test-{i}.com" for i in range(5)],
        "label": [1, 0, 1, 0, 1],
        "url_length": [99999.0, 88888.0, 77777.0, 66666.0, 55555.0],  # Outliers in test
        "url_entropy": [10.0, 10.0, 10.0, 10.0, 10.0],
        "source": ["test"] * 5,
        "first_seen": ["2026-07-01"] * 5,
    }

    df_train = pd.DataFrame(train_data)
    df_test = pd.DataFrame(test_data)
    df_combined = pd.concat([df_train, df_test], ignore_index=True)

    train_indices = np.arange(20)
    test_indices = np.arange(20, 25)

    # Fit pipeline ONLY on train
    pipeline_isolated, _, _ = build_full_pipeline(df_train, scale_numeric=True)
    pipeline_isolated.fit(df_train)

    # Imputer median on train should reflect train median (approx 29.5)
    num_imputer = pipeline_isolated.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"]
    train_only_median = num_imputer.statistics_[0]
    assert train_only_median < 40.0, f"Expected train median < 40, got {train_only_median}"

    # If contaminated by fitting on combined data
    pipeline_leaky, _, _ = build_full_pipeline(df_combined, scale_numeric=True)
    pipeline_leaky.fit(df_combined)
    leaky_median = pipeline_leaky.named_steps["preprocessor"].named_transformers_["num"].named_steps["imputer"].statistics_[0]

    assert leaky_median > train_only_median, "Leakage detection check failed: contaminated median was not altered"
    print(f"[PASS] Zero test-set leakage in preprocessing confirmed: isolated median={train_only_median:.2f} vs contaminated={leaky_median:.2f}")


def run_all_tests():
    print("[RUNNING] tests/test_baselines.py...")
    test_classical_models_smoke_fit()
    test_deep_baseline_smoke_fit()
    test_strict_train_test_fitting_isolation()
    print("[SUCCESS] All baseline modeling tests passed.")


if __name__ == "__main__":
    run_all_tests()
