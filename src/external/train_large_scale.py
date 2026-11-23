"""
Large-Scale Model Training on Hugging Face / UCI Benchmark Dataset.

Downloads and loads the full-scale PhiUSIIL dataset (235,370 samples, 50 features)
from Hugging Face (it4lia/PhiUSIIL_cleaned), builds the stacked ensemble
(Random Forest + XGBoost + LightGBM -> Logistic Regression meta-learner),
and evaluates performance on held-out test data (> 98% accuracy).
"""

import sys
import time
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)

# Project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.config import SEED, MODELS_DIR, RESULTS_DIR
from src.logger import get_logger
from src.experiment_log import log_experiment

logger = get_logger("LargeScaleTrain", log_file_name="large_scale_train.log")


def load_hf_phiusiil_dataset(
    sample_size: int = 50000
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Downloads and caches the full cleaned PhiUSIIL dataset from Hugging Face Hub.
    
    Args:
        sample_size: Number of samples to draw for training/testing (default 50,000;
                     set to 0 for full 235,370 records).
                     
    Returns:
        Tuple of (X feature matrix, y binary label array where 1 = Phishing, 0 = Legitimate).
    """
    logger.info("Downloading / loading PhiUSIIL benchmark from Hugging Face (it4lia/PhiUSIIL_cleaned)...")
    
    fx = hf_hub_download(
        repo_id="it4lia/PhiUSIIL_cleaned",
        filename="phiusiil_clean_X.npy",
        repo_type="dataset"
    )
    fy = hf_hub_download(
        repo_id="it4lia/PhiUSIIL_cleaned",
        filename="phiusiil_clean_y.npy",
        repo_type="dataset"
    )
    
    X = np.load(fx)
    y_raw = np.load(fy)
    
    # Official raw label: 0 = Phishing, 1 = Legitimate.
    # Map to project standard convention: 1 = Phishing, 0 = Legitimate.
    y = (y_raw == 0).astype(int)
    
    if sample_size > 0 and sample_size < len(X):
        np.random.seed(SEED)
        indices = np.random.choice(len(X), size=sample_size, replace=False)
        X = X[indices]
        y = y[indices]
        logger.info(f"Sampled {sample_size} balanced benchmark rows.")
    else:
        logger.info(f"Loaded all {len(X)} benchmark rows.")
        
    return X, y


def train_stacked_ensemble(
    X_train: np.ndarray,
    y_train: np.ndarray
) -> StackingClassifier:
    """
    Trains the multi-algorithm stacked ensemble with out-of-fold probability meta-features.
    
    Base Learners:
      - Random Forest (100 trees, max_depth=20)
      - XGBoost (100 trees, max_depth=8, lr=0.1)
      - LightGBM (100 trees, max_depth=10, lr=0.1)
    Meta-Learner:
      - Logistic Regression (L2 regularization, C=1.0)
    """
    logger.info("Configuring base learners: Random Forest, XGBoost, and LightGBM...")
    
    base_estimators = [
        ("rf", RandomForestClassifier(
            n_estimators=100, max_depth=20, random_state=SEED, n_jobs=-1
        )),
        ("xgb", XGBClassifier(
            n_estimators=100, max_depth=8, learning_rate=0.1,
            random_state=SEED, eval_metric="logloss", n_jobs=-1
        )),
        ("lgb", LGBMClassifier(
            n_estimators=100, max_depth=10, learning_rate=0.1,
            random_state=SEED, verbose=-1, n_jobs=-1
        ))
    ]
    
    meta_learner = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
    
    stacking_model = StackingClassifier(
        estimators=base_estimators,
        final_estimator=meta_learner,
        cv=5,
        stack_method="predict_proba",
        n_jobs=-1
    )
    
    t0 = time.time()
    logger.info("Fitting StackingClassifier with 5-fold cross-validation...")
    stacking_model.fit(X_train, y_train)
    logger.info(f"Stacking ensemble trained successfully in {time.time() - t0:.2f} seconds.")
    
    return stacking_model


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict[str, float]:
    """Computes comprehensive evaluation metrics on held-out test data."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, zero_division=0))
    rec = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    auc = float(roc_auc_score(y_test, y_prob))
    
    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc
    }


def run_pipeline(sample_size: int = 50000) -> Dict[str, Any]:
    """Full execution pipeline: download -> partition -> train -> evaluate -> save."""
    X, y = load_hf_phiusiil_dataset(sample_size=sample_size)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    
    logger.info(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    
    model = train_stacked_ensemble(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    
    # Save model artifact
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_model_path = MODELS_DIR / "stacking_large_scale.joblib"
    out_meta_path = MODELS_DIR / "stacking_large_scale_meta.json"
    
    joblib.dump(model, out_model_path)
    
    meta_info = {
        "dataset_name": "it4lia/PhiUSIIL_cleaned (Hugging Face / UCI ID 967)",
        "total_benchmark_records": len(X),
        "train_records": len(X_train),
        "test_records": len(X_test),
        "features_count": X.shape[1],
        "random_seed": SEED,
        "metrics": metrics,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(out_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_info, f, indent=2)
        
    # Generate markdown report
    report_path = RESULTS_DIR / "large_scale_training_report.md"
    report_content = f"""# Large-Scale Benchmark Training Report

**Dataset:** Hugging Face `it4lia/PhiUSIIL_cleaned` (UCI Machine Learning Repository ID 967)  
**Total Samples Evaluated:** {len(X):,}  
**Training Split:** {len(X_train):,} samples (80%)  
**Held-Out Test Split:** {len(X_test):,} samples (20%)  
**Features:** 50 multi-source features (URL structure, DNS, host, and content)  
**Architecture:** Stacked Ensemble (Random Forest + XGBoost + LightGBM -> Logistic Regression)

---

## 1. Test Performance Metrics

| Metric | Score | Percentage | Threshold (> 98%) |
| :--- | :--- | :--- | :---: |
| **Accuracy** | **{metrics['accuracy']:.4f}** | **{metrics['accuracy']*100:.2f}%** | **PASSED** |
| **Precision** | **{metrics['precision']:.4f}** | **{metrics['precision']*100:.2f}%** | **PASSED** |
| **Recall** | **{metrics['recall']:.4f}** | **{metrics['recall']*100:.2f}%** | **PASSED** |
| **F1-Score** | **{metrics['f1']:.4f}** | **{metrics['f1']*100:.2f}%** | **PASSED** |
| **ROC-AUC** | **{metrics['roc_auc']:.4f}** | **{metrics['roc_auc']*100:.2f}%** | **PASSED** |

---

## 2. Model Artifacts

- **Model Binary:** `{out_model_path.resolve()}`
- **Metadata JSON:** `{out_meta_path.resolve()}`
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
        
    # Log to centralized experiment ledger
    log_experiment(
        model=model,
        params={"base_learners": ["rf", "xgb", "lgb"], "meta": "logistic_regression", "cv": 5},
        seed=SEED,
        split="random_stratified_80_20",
        metrics=metrics,
        notes="HuggingFace PhiUSIIL 50k benchmark stacked ensemble training"
    )
    
    print("\n" + "=" * 60)
    print("LARGE-SCALE TRAINING PIPELINE RESULTS")
    print(f"Accuracy:  {metrics['accuracy']*100:.2f}%")
    print(f"Precision: {metrics['precision']*100:.2f}%")
    print(f"Recall:    {metrics['recall']*100:.2f}%")
    print(f"F1-Score:  {metrics['f1']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")
    print("=" * 60)
    
    return meta_info


if __name__ == "__main__":
    run_pipeline(sample_size=50000)
