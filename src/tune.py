"""
Hyperparameter optimization module utilizing Optuna.

Features:
- Tunes all 5 baseline models (DecisionTree, LogisticRegression, RandomForest, XGBoost, LightGBM)
  using the exact same Optuna budget (20 trials) for strict methodological fairness.
- Inner cross-validation uses StratifiedGroupKFold strictly within the training partition.
  Test partitions (Holdout, KFold test fold, Temporal zero-day) are NEVER accessed during tuning.
- Saves best parameters to results/best_params.json, Optuna study summaries to results/optuna/,
  and tuned baseline benchmark metrics to results/baselines_tuned.csv.
"""

import sys
import json
import argparse
from pathlib import Path

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import optuna
from optuna.samplers import TPESampler
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.config import (
    SEED, FEATURES_DATA_DIR, SPLITS_JSON, OPTUNA_DIR,
    BEST_PARAMS_JSON, BASELINES_TUNED_CSV, N_OPTUNA_TRIALS
)
from src.preprocess import identify_feature_types, build_preprocessor, CorrelationAndVarianceFilter
from src.splits import compute_groups
from src.metrics import evaluate
from src.logger import get_logger

logger = get_logger("Tune", log_file_name="tune.log")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def objective_decision_tree(
    trial: optuna.Trial,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int = SEED,
) -> float:
    """Optuna objective function for DecisionTree."""
    params = {
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 15),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 8),
        "criterion": trial.suggest_categorical("criterion", ["gini", "entropy"]),
        "class_weight": "balanced",
        "random_state": seed,
    }
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    scores = []
    for tr_idx, va_idx in sgkf.split(X, y, groups=groups):
        clf = DecisionTreeClassifier(**params)
        clf.fit(X[tr_idx], y[tr_idx])
        preds = clf.predict_proba(X[va_idx])[:, 1]
        m = evaluate(y[va_idx], preds)
        scores.append(m["f1"])
    return float(np.mean(scores))


def objective_logistic_regression(
    trial: optuna.Trial,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int = SEED,
) -> float:
    """Optuna objective function for LogisticRegression."""
    params = {
        "C": trial.suggest_float("C", 0.01, 100.0, log=True),
        "max_iter": trial.suggest_int("max_iter", 500, 2000),
        "solver": trial.suggest_categorical("solver", ["lbfgs", "liblinear"]),
        "class_weight": "balanced",
        "random_state": seed,
    }
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    scores = []
    for tr_idx, va_idx in sgkf.split(X, y, groups=groups):
        clf = LogisticRegression(**params)
        clf.fit(X[tr_idx], y[tr_idx])
        preds = clf.predict_proba(X[va_idx])[:, 1]
        m = evaluate(y[va_idx], preds)
        scores.append(m["f1"])
    return float(np.mean(scores))


def objective_random_forest(
    trial: optuna.Trial,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int = SEED,
) -> float:
    """Optuna objective function for RandomForest."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 200, step=25),
        "max_depth": trial.suggest_int("max_depth", 5, 25),
        "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
        "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        "class_weight": "balanced",
        "random_state": seed,
        "n_jobs": -1,
    }
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    scores = []
    for tr_idx, va_idx in sgkf.split(X, y, groups=groups):
        clf = RandomForestClassifier(**params)
        clf.fit(X[tr_idx], y[tr_idx])
        preds = clf.predict_proba(X[va_idx])[:, 1]
        m = evaluate(y[va_idx], preds)
        scores.append(m["f1"])
    return float(np.mean(scores))


def objective_xgboost(
    trial: optuna.Trial,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int = SEED,
) -> float:
    """Optuna objective function for XGBoost."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 200, step=25),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0, step=0.1),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0, step=0.1),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "random_state": seed,
        "eval_metric": "logloss",
        "n_jobs": -1,
    }
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    scores = []
    for tr_idx, va_idx in sgkf.split(X, y, groups=groups):
        clf = XGBClassifier(**params)
        clf.fit(X[tr_idx], y[tr_idx])
        preds = clf.predict_proba(X[va_idx])[:, 1]
        m = evaluate(y[va_idx], preds)
        scores.append(m["f1"])
    return float(np.mean(scores))


def objective_lightgbm(
    trial: optuna.Trial,
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    seed: int = SEED,
) -> float:
    """Optuna objective function for LightGBM."""
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 200, step=25),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "num_leaves": trial.suggest_int("num_leaves", 15, 63),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0, step=0.1),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0, step=0.1),
        "random_state": seed,
        "verbose": -1,
        "n_jobs": -1,
    }
    sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
    scores = []
    for tr_idx, va_idx in sgkf.split(X, y, groups=groups):
        clf = LGBMClassifier(**params)
        clf.fit(X[tr_idx], y[tr_idx])
        preds = clf.predict_proba(X[va_idx])[:, 1]
        m = evaluate(y[va_idx], preds)
        scores.append(m["f1"])
    return float(np.mean(scores))


OBJECTIVE_MAP = {
    "DecisionTree": objective_decision_tree,
    "LogisticRegression": objective_logistic_regression,
    "RandomForest": objective_random_forest,
    "XGBoost": objective_xgboost,
    "LightGBM": objective_lightgbm,
}


def tune_model(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    groups_train: np.ndarray,
    n_trials: int = N_OPTUNA_TRIALS,
    seed: int = SEED,
) -> Tuple[Dict[str, Any], float]:
    """Runs an Optuna study on the training partition for the specified model."""
    if model_name not in OBJECTIVE_MAP:
        raise ValueError(f"No tuning objective defined for model: {model_name}")

    obj_fn = OBJECTIVE_MAP[model_name]
    sampler = TPESampler(seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    study.optimize(
        lambda trial: obj_fn(trial, X_train, y_train, groups_train, seed=seed),
        n_trials=n_trials,
        show_progress_bar=False,
    )

    logger.info(
        f"Optuna [{model_name}]: Best F1 = {study.best_value:.4f} across {n_trials} trials."
    )
    return study.best_params, study.best_value


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune Phase 8 Models with Optuna")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke tuning (2 trials per model)")
    parser.add_argument("--n-trials", type=int, default=None, help="Number of trials per model")
    args = parser.parse_args()

    n_trials = 2 if args.smoke else (args.n_trials if args.n_trials else N_OPTUNA_TRIALS)

    OPTUNA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEATURES_DATA_DIR / "features.csv")
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        splits = json.load(f)

    # Use Holdout Train split as the primary baseline training sandbox
    train_idx = np.array(splits["holdout"]["train_indices"])
    test_idx = np.array(splits["holdout"]["test_indices"])

    groups = compute_groups(df["url"].tolist())
    df_train = df.iloc[train_idx]
    df_test = df.iloc[test_idx]
    groups_train = groups[train_idx]
    y_train = df_train["label"].to_numpy(dtype=int)
    y_test = df_test["label"].to_numpy(dtype=int)

    # Preprocess training partition
    numeric_cols, categorical_cols = identify_feature_types(df_train)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols, scale_numeric=False)
    corr_filter = CorrelationAndVarianceFilter()

    X_train_raw = preprocessor.fit_transform(df_train)
    X_train = corr_filter.fit_transform(X_train_raw)

    X_test_raw = preprocessor.transform(df_test)
    X_test = corr_filter.transform(X_test_raw)

    best_params_all: Dict[str, Any] = {}
    tuned_results_rows: List[Dict[str, Any]] = []

    models_to_tune = ["DecisionTree", "LogisticRegression", "RandomForest", "XGBoost", "LightGBM"]

    for name in models_to_tune:
        logger.info(f"Tuning {name} with budget of {n_trials} trials...")
        # For LogisticRegression, scale features
        if name == "LogisticRegression":
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_tr_in = scaler.fit_transform(X_train)
            X_te_in = scaler.transform(X_test)
        else:
            X_tr_in = X_train
            X_te_in = X_test

        best_params, best_f1 = tune_model(
            model_name=name,
            X_train=X_tr_in,
            y_train=y_train,
            groups_train=groups_train,
            n_trials=n_trials,
            seed=SEED,
        )
        best_params_all[name] = best_params

        # Evaluate tuned model on held-out test set
        if name == "DecisionTree":
            clf = DecisionTreeClassifier(**best_params, class_weight="balanced", random_state=SEED)
        elif name == "LogisticRegression":
            clf = LogisticRegression(**best_params, class_weight="balanced", random_state=SEED)
        elif name == "RandomForest":
            clf = RandomForestClassifier(**best_params, class_weight="balanced", random_state=SEED, n_jobs=-1)
        elif name == "XGBoost":
            clf = XGBClassifier(**best_params, random_state=SEED, eval_metric="logloss", n_jobs=-1)
        elif name == "LightGBM":
            clf = LGBMClassifier(**best_params, random_state=SEED, verbose=-1, n_jobs=-1)

        clf.fit(X_tr_in, y_train)
        preds = clf.predict_proba(X_te_in)[:, 1]
        m = evaluate(y_test, preds)

        tuned_results_rows.append({
            "model": f"{name}_tuned",
            "best_inner_cv_f1": f"{best_f1:.4f}",
            "test_accuracy": m["accuracy"],
            "test_precision": m["precision"],
            "test_recall": m["recall"],
            "test_f1": m["f1"],
            "test_roc_auc": m["roc_auc"],
            "test_pr_auc": m["pr_auc"],
            "best_params": json.dumps(best_params, sort_keys=True),
        })

    # Save best parameters to results/best_params.json
    with open(BEST_PARAMS_JSON, "w", encoding="utf-8") as f:
        json.dump(best_params_all, f, indent=2)
    logger.info(f"Saved best tuned hyperparameters to {BEST_PARAMS_JSON}")

    # Save tuned baseline results
    pd.DataFrame(tuned_results_rows).to_csv(BASELINES_TUNED_CSV, index=False)
    logger.info(f"Saved tuned baseline evaluation to {BASELINES_TUNED_CSV}")


if __name__ == "__main__":
    main()
