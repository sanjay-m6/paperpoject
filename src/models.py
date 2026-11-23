"""
Model factory module for Phishing Detection Framework baselines.

Provides factory functions returning the 5 classical baseline classifiers:
1. Decision Tree (DecisionTreeClassifier)
2. Logistic Regression (LogisticRegression)
3. Random Forest (RandomForestClassifier)
4. XGBoost (XGBClassifier)
5. LightGBM (LGBMClassifier)

Applies un-tuned sensible defaults from src.config, reproducibility seeds,
and handles class weight / scale_pos_weight for imbalance adjustment.
"""

from typing import Dict, Any, Optional, Union
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from src.config import (
    SEED, DT_PARAMS, LR_PARAMS, RF_PARAMS, XGB_PARAMS, LGBM_PARAMS
)

# Optional third-party gradient boosting frameworks
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LGBMClassifier = None
    LIGHTGBM_AVAILABLE = False


CLASSICAL_MODEL_NAMES = [
    "DecisionTree",
    "LogisticRegression",
    "RandomForest",
    "XGBoost",
    "LightGBM",
]


def get_model(
    model_name: str,
    seed: int = SEED,
    scale_pos_weight: float = 1.0,
    **kwargs: Any,
) -> Any:
    """
    Instantiates and returns a classical baseline classifier configured with sensible defaults.

    Args:
        model_name: Model identifier ('DecisionTree', 'LogisticRegression',
                    'RandomForest', 'XGBoost', 'LightGBM').
        seed: Random state seed for reproducible fitting and subsampling.
        scale_pos_weight: Ratio of negative to positive samples (for XGBoost / LightGBM).
        **kwargs: Parameter overrides passed directly to the model constructor.

    Returns:
        Configured scikit-learn compatible classifier instance.
    """
    normalized_name = model_name.strip()

    if normalized_name in ("DecisionTree", "dt", "decision_tree"):
        params = dict(DT_PARAMS)
        params["random_state"] = seed
        params.update(kwargs)
        return DecisionTreeClassifier(**params)

    elif normalized_name in ("LogisticRegression", "lr", "logistic_regression"):
        params = dict(LR_PARAMS)
        params["random_state"] = seed
        params.update(kwargs)
        return LogisticRegression(**params)

    elif normalized_name in ("RandomForest", "rf", "random_forest"):
        params = dict(RF_PARAMS)
        params["random_state"] = seed
        params["n_jobs"] = -1
        params.update(kwargs)
        return RandomForestClassifier(**params)

    elif normalized_name in ("XGBoost", "xgb", "xgboost"):
        if not XGBOOST_AVAILABLE or XGBClassifier is None:
            raise ImportError(
                "xgboost is not installed. Please install xgboost>=2.0.0 or run in an environment with xgboost."
            )
        params = dict(XGB_PARAMS)
        params["random_state"] = seed
        params["scale_pos_weight"] = scale_pos_weight
        params["n_jobs"] = -1
        params.update(kwargs)
        return XGBClassifier(**params)

    elif normalized_name in ("LightGBM", "lgbm", "lightgbm"):
        if not LIGHTGBM_AVAILABLE or LGBMClassifier is None:
            raise ImportError(
                "lightgbm is not installed. Please install lightgbm>=4.0.0 or run in an environment with lightgbm."
            )
        params = dict(LGBM_PARAMS)
        params["random_state"] = seed
        params["scale_pos_weight"] = scale_pos_weight
        params["n_jobs"] = -1
        params.update(kwargs)
        return LGBMClassifier(**params)

    else:
        valid = ", ".join(CLASSICAL_MODEL_NAMES)
        raise ValueError(f"Unknown model_name '{model_name}'. Valid choices are: {valid}")


def get_all_baseline_models(
    seed: int = SEED,
    scale_pos_weight: float = 1.0,
) -> Dict[str, Any]:
    """
    Returns a dictionary mapping standard model identifiers to un-fitted estimator instances.
    """
    return {
        name: get_model(name, seed=seed, scale_pos_weight=scale_pos_weight)
        for name in CLASSICAL_MODEL_NAMES
    }
