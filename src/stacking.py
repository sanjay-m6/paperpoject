"""
Domain-Isolated Stacking Ensemble Classifier for Phishing Website Detection.

Architecture:
- Level-0 Base Learners: RandomForest, XGBoost, LightGBM.
- Level-1 Meta-Learner: Regularized Logistic Regression (L2 penalty).
- Out-of-fold probability meta-features generated via StratifiedGroupKFold
  grouped strictly by apex registered domain / shared host to prevent domain leakage.
- Passthrough Option: Concatenates original multi-source features to meta-features.
- Ablation Options: Supports simple averaging and sub-combinations of base learners.
"""

from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold

from src.config import SEED
from src.models import get_model
from src.logger import get_logger

logger = get_logger("Stacking", log_file_name="stacking.log")


class DomainIsolatedStackingClassifier(ClassifierMixin, BaseEstimator):
    """
    Two-stage Stacking Ensemble with strict domain-isolated out-of-fold cross-validation.
    """
    _estimator_type = "classifier"

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        return tags
    def __init__(
        self,
        base_learners: Optional[Dict[str, Any]] = None,
        meta_learner: Optional[Any] = None,
        n_splits: int = 5,
        passthrough: bool = False,
        simple_average: bool = False,
        seed: int = SEED,
    ):
        self.base_learners = base_learners
        self.meta_learner = meta_learner
        self.n_splits = n_splits
        self.passthrough = passthrough
        self.simple_average = simple_average
        self.seed = seed

        # State attributes
        self.fitted_base_learners_: Dict[str, Any] = {}
        self.meta_learner_: Optional[Any] = None
        self.oof_predictions_: Optional[np.ndarray] = None
        self.oof_labels_: Optional[np.ndarray] = None
        self.base_learner_names_: List[str] = []

    def _init_default_models(self) -> None:
        """Initializes default base and meta-learners if not supplied."""
        if self.base_learners is None:
            self.base_learners = {
                "RandomForest": get_model("RandomForest", seed=self.seed),
                "XGBoost": get_model("XGBoost", seed=self.seed),
                "LightGBM": get_model("LightGBM", seed=self.seed),
            }
        self.base_learner_names_ = list(self.base_learners.keys())

        if self.meta_learner is None and not self.simple_average:
            self.meta_learner = LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=self.seed,
                solver="lbfgs",
            )

    def fit(
        self,
        X: Union[np.ndarray, Any],
        y: Union[np.ndarray, Any],
        groups: Optional[np.ndarray] = None,
    ) -> "DomainIsolatedStackingClassifier":
        """
        Fits base learners using out-of-fold cross-validation to construct meta-features,
        trains the meta-learner on out-of-fold predictions, and refits base learners on all data.

        Args:
            X: Training feature matrix.
            y: Binary target labels (0 = legitimate, 1 = phishing).
            groups: Group keys (e.g. registered domains) to enforce domain isolation.
        """
        self._init_default_models()
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)
        n_samples = len(X_arr)

        if groups is None:
            # Fallback if no groups provided (treat each sample as distinct group)
            groups = np.arange(n_samples)
        else:
            groups = np.asarray(groups)

        # 1. Out-of-fold cross-validation generation
        n_base = len(self.base_learner_names_)
        oof_probs = np.zeros((n_samples, n_base), dtype=float)
        oof_counts = np.zeros(n_samples, dtype=int)

        sgkf = StratifiedGroupKFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)

        for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(X_arr, y_arr, groups=groups)):
            # Strict domain leakage assertion: check intersection between train and val groups
            train_groups = set(groups[train_idx])
            val_groups = set(groups[val_idx])
            overlap = train_groups & val_groups
            if overlap:
                raise RuntimeError(
                    f"Group leakage detected in stacking fold {fold_idx}! Overlapping groups: {overlap}"
                )

            X_tr, y_tr = X_arr[train_idx], y_arr[train_idx]
            X_va = X_arr[val_idx]

            for i, name in enumerate(self.base_learner_names_):
                model_clone = clone(self.base_learners[name])
                model_clone.fit(X_tr, y_tr)

                if hasattr(model_clone, "predict_proba"):
                    val_pred = model_clone.predict_proba(X_va)[:, 1]
                else:
                    val_pred = model_clone.predict(X_va).astype(float)

                oof_probs[val_idx, i] = val_pred

            oof_counts[val_idx] += 1

        self.oof_predictions_ = oof_probs
        self.oof_labels_ = y_arr
        self.classes_ = np.unique(y_arr)
        self.n_features_in_ = X_arr.shape[1]

        # 2. Train the meta-learner on out-of-fold predictions
        if not self.simple_average:
            if self.passthrough:
                meta_X = np.hstack([oof_probs, X_arr])
            else:
                meta_X = oof_probs

            self.meta_learner_ = clone(self.meta_learner)
            self.meta_learner_.fit(meta_X, y_arr)
            logger.info("Fitted Level-1 Meta-Learner (LogisticRegression) on out-of-fold meta-features.")

        # 3. Refit all base learners on the full training partition
        self.fitted_base_learners_ = {}
        for name in self.base_learner_names_:
            full_model = clone(self.base_learners[name])
            full_model.fit(X_arr, y_arr)
            self.fitted_base_learners_[name] = full_model

        logger.info(f"Fitted {len(self.fitted_base_learners_)} Level-0 Base Learners on full training set.")
        return self

    def predict_proba(self, X: Union[np.ndarray, Any]) -> np.ndarray:
        """Computes predicted probabilities from the ensemble."""
        X_arr = np.asarray(X, dtype=float)
        n_samples = len(X_arr)
        n_base = len(self.base_learner_names_)

        base_probs = np.zeros((n_samples, n_base), dtype=float)
        for i, name in enumerate(self.base_learner_names_):
            model = self.fitted_base_learners_[name]
            if hasattr(model, "predict_proba"):
                base_probs[:, i] = model.predict_proba(X_arr)[:, 1]
            else:
                base_probs[:, i] = model.predict(X_arr).astype(float)

        if self.simple_average:
            avg_prob = np.mean(base_probs, axis=1)
            return np.column_stack([1.0 - avg_prob, avg_prob])

        if self.passthrough:
            meta_X = np.hstack([base_probs, X_arr])
        else:
            meta_X = base_probs

        return self.meta_learner_.predict_proba(meta_X)

    def predict(self, X: Union[np.ndarray, Any], threshold: float = 0.5) -> np.ndarray:
        """Returns binary predictions using specified decision threshold."""
        prob_phishing = self.predict_proba(X)[:, 1]
        return (prob_phishing >= threshold).astype(int)
