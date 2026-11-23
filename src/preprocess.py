"""
Preprocessing module for Phishing Detection Framework.

Constructs scikit-learn Pipeline and ColumnTransformer workflows:
- Numeric: Median imputation with missing indicators, optional scaling (tree vs. linear).
- Categorical: Rare category grouping and one-hot encoding fit strictly on training folds.
- High-correlation (|r| > 0.95) and zero-variance feature pruning fit on training data.
- Configurable leakage feature exclusion (e.g. fetch_failed).
- Modality-based feature grouping masks for ablation studies.
"""

from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.config import (
    SEED, RARE_CATEGORY_MIN_FREQ, CORRELATION_THRESHOLD,
    EXCLUDE_LEAKAGE_FEATURES, LEAKAGE_FEATURES
)
from src.logger import get_logger

logger = get_logger("Preprocess", log_file_name="preprocess.log")


class CorrelationAndVarianceFilter(BaseEstimator, TransformerMixin):
    """
    Scikit-learn compatible transformer that drops constant features
    and one feature from each pair with |Pearson correlation| > threshold.
    Fit strictly on training data.
    """
    def __init__(self, threshold: float = CORRELATION_THRESHOLD):
        self.threshold = threshold
        self.to_drop_indices_: List[int] = []
        self.feature_names_in_: Optional[List[str]] = None
        self.remaining_feature_names_: Optional[List[str]] = None

    def fit(self, X: Union[np.ndarray, pd.DataFrame], y: Optional[Any] = None) -> "CorrelationAndVarianceFilter":
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
            X_arr = X.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)
            self.feature_names_in_ = [f"feat_{i}" for i in range(X_arr.shape[1])]

        n_features = X_arr.shape[1]
        drop_set = set()

        # 1. Detect constant columns (variance == 0 or all identical)
        variances = np.nanvar(X_arr, axis=0)
        for i in range(n_features):
            if np.isnan(variances[i]) or variances[i] <= 1e-12:
                drop_set.add(i)

        # 2. Detect multicollinear pairs with |correlation| > threshold
        valid_indices = [i for i in range(n_features) if i not in drop_set]
        if len(valid_indices) > 1:
            sub_arr = X_arr[:, valid_indices]
            # Replace NaNs with column medians for correlation calculation
            col_medians = np.nanmedian(sub_arr, axis=0)
            inds = np.where(np.isnan(sub_arr))
            sub_arr_imputed = sub_arr.copy()
            sub_arr_imputed[inds] = np.take(col_medians, inds[1])

            corr_matrix = np.corrcoef(sub_arr_imputed, rowvar=False)
            n_sub = len(valid_indices)
            for i in range(n_sub):
                for j in range(i + 1, n_sub):
                    orig_i = valid_indices[i]
                    orig_j = valid_indices[j]
                    if orig_i in drop_set or orig_j in drop_set:
                        continue
                    r_val = corr_matrix[i, j]
                    if not np.isnan(r_val) and abs(r_val) > self.threshold:
                        # Drop the second feature in the correlated pair
                        drop_set.add(orig_j)

        self.to_drop_indices_ = sorted(list(drop_set))
        keep_indices = [i for i in range(n_features) if i not in drop_set]
        self.remaining_feature_names_ = [self.feature_names_in_[i] for i in keep_indices]

        logger.info(
            f"CorrelationAndVarianceFilter: Dropping {len(self.to_drop_indices_)} features "
            f"out of {n_features} (threshold={self.threshold})."
        )
        return self

    def transform(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            X_arr = X.to_numpy(dtype=float)
        else:
            X_arr = np.asarray(X, dtype=float)

        keep_indices = [i for i in range(X_arr.shape[1]) if i not in self.to_drop_indices_]
        return X_arr[:, keep_indices]

    def get_feature_names_out(self, input_features: Optional[List[str]] = None) -> List[str]:
        if self.remaining_feature_names_ is not None:
            return self.remaining_feature_names_
        if input_features is not None:
            return [input_features[i] for i in range(len(input_features)) if i not in self.to_drop_indices_]
        return [f"feat_{i}" for i in range(len(self.feature_names_in_) - len(self.to_drop_indices_))]


def identify_feature_types(
    df: pd.DataFrame,
    exclude_leakage: bool = EXCLUDE_LEAKAGE_FEATURES
) -> Tuple[List[str], List[str]]:
    """
    Segregates dataset columns into numeric and categorical feature lists,
    filtering metadata and leakage attributes.
    """
    metadata_cols = {"url", "label", "source", "first_seen", "collected_at"}
    leakage_cols = set(LEAKAGE_FEATURES) if exclude_leakage else set()

    candidate_cols = [
        c for c in df.columns
        if c not in metadata_cols and c not in leakage_cols
    ]

    categorical_cols = []
    numeric_cols = []

    for col in candidate_cols:
        dtype = df[col].dtype
        if dtype == "object" or dtype.name == "category" or col in ("url_tld", "ssl_issuer_org"):
            categorical_cols.append(col)
        else:
            numeric_cols.append(col)

    return numeric_cols, categorical_cols


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    scale_numeric: bool = False,
    rare_min_freq: int = RARE_CATEGORY_MIN_FREQ,
) -> ColumnTransformer:
    """
    Constructs ColumnTransformer pipeline with median imputation and one-hot encoding.

    Args:
        numeric_cols: List of numerical feature names.
        categorical_cols: List of categorical feature names.
        scale_numeric: If True, applies StandardScaler (for linear models).
        rare_min_freq: Minimum frequency threshold to group rare categories.

    Returns:
        Configured ColumnTransformer instance.
    """
    # Numeric Pipeline
    num_steps: List[Tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True))
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=num_steps)

    # Categorical Pipeline (Rare grouping via min_frequency + OneHotEncoder)
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            min_frequency=rare_min_freq,
        )),
    ])

    transformers = []
    if numeric_cols:
        transformers.append(("num", numeric_transformer, numeric_cols))
    if categorical_cols:
        transformers.append(("cat", categorical_transformer, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_full_pipeline(
    df: pd.DataFrame,
    scale_numeric: bool = False,
    exclude_leakage: bool = EXCLUDE_LEAKAGE_FEATURES,
    corr_threshold: float = CORRELATION_THRESHOLD,
) -> Tuple[Pipeline, List[str], List[str]]:
    """
    Builds the end-to-end preprocessing pipeline combining ColumnTransformer
    with CorrelationAndVarianceFilter.

    Args:
        df: Input dataframe to inspect feature column names.
        scale_numeric: False for tree models (RF, XGB, LGBM), True for Linear Regression.
        exclude_leakage: Whether to exclude fetch_failed and timing artifacts.
        corr_threshold: Pearson correlation cutoff.

    Returns:
        (pipeline, numeric_cols, categorical_cols)
    """
    numeric_cols, categorical_cols = identify_feature_types(df, exclude_leakage=exclude_leakage)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols, scale_numeric=scale_numeric)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("corr_filter", CorrelationAndVarianceFilter(threshold=corr_threshold)),
    ])

    return pipeline, numeric_cols, categorical_cols


def get_feature_group_masks(feature_names: List[str]) -> Dict[str, np.ndarray]:
    """
    Generates boolean masks for feature subsets to support Phase 9 ablation experiments:
    1. 'url_only': URL lexical features
    2. 'url_and_dom': URL + Host/WHOIS features
    3. 'url_dom_ssl': URL + Host + SSL features
    4. 'full_fusion': URL + Host + SSL + Content DOM features
    """
    n_feats = len(feature_names)

    url_mask = np.array([f.startswith("url_") or "url_" in f for f in feature_names], dtype=bool)
    dom_mask = np.array([f.startswith("dom_") or "dom_" in f for f in feature_names], dtype=bool)
    ssl_mask = np.array([f.startswith("ssl_") or "ssl_" in f for f in feature_names], dtype=bool)
    cnt_mask = np.array([f.startswith("cnt_") or "cnt_" in f for f in feature_names], dtype=bool)

    masks = {
        "url_only": url_mask,
        "url_and_dom": url_mask | dom_mask,
        "url_dom_ssl": url_mask | dom_mask | ssl_mask,
        "full_fusion": url_mask | dom_mask | ssl_mask | cnt_mask,
    }

    # Ensure mask has at least one active feature
    for name, mask in masks.items():
        if not np.any(mask):
            masks[name] = np.ones(n_feats, dtype=bool)

    return masks
