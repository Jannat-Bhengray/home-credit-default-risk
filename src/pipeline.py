"""Build scikit-learn Pipelines: feature engineering -> preprocessing -> model.

All preprocessing (imputation, encoding, scaling) lives inside the Pipeline, so
it is fitted on the training folds only and travels with the saved model.
"""
from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   QuantileTransformer, StandardScaler)
from sklearn.tree import DecisionTreeClassifier

from src.config import RANDOM_STATE
from src.features import add_engineered_features

# Which preprocessing each model family needs
MODEL_PREPROCESSING = {
    "logistic_regression": "linear",
    "decision_tree": "tree",
    "random_forest": "tree",
    "hist_gradient_boosting": "boosting",
}


def _one_hot() -> OneHotEncoder:
    # Categories seen in <0.5% of training rows are grouped as "infrequent";
    # unseen categories at prediction time are mapped to that group as well.
    return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.005,
                         sparse_output=False)


def build_preprocessor(kind: str, scaler: str = "quantile") -> ColumnTransformer:
    """ColumnTransformer for numeric and categorical columns.

    kind:
      * "linear"   - median imputation + missing-value indicators + scaling + one-hot.
                     Scaling matters for regularised Logistic Regression. The
                     quantile scaler maps skewed amounts (income max = 117M) to a
                     normal shape, so extreme values do not dominate.
      * "tree"     - median imputation + one-hot (trees need no scaling).
      * "boosting" - numeric passthrough: HistGradientBoosting handles NaN natively.
    """
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", _one_hot()),
    ])
    if kind == "linear":
        scale = (QuantileTransformer(output_distribution="normal", random_state=RANDOM_STATE)
                 if scaler == "quantile" else StandardScaler())
        numeric = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", scale),
        ])
    elif kind == "tree":
        numeric = SimpleImputer(strategy="median")
    elif kind == "boosting":
        numeric = "passthrough"
    else:
        raise ValueError(f"unknown preprocessing kind: {kind}")

    return ColumnTransformer(
        [("num", numeric, make_column_selector(dtype_include=np.number)),
         ("cat", categorical, make_column_selector(dtype_exclude=np.number))],
        verbose_feature_names_out=False,
    )


def build_estimator(name: str, **params):
    """Return an unfitted classifier with sensible, explainable defaults."""
    if name == "logistic_regression":
        model = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)
    elif name == "decision_tree":
        model = DecisionTreeClassifier(max_depth=8, min_samples_leaf=200,
                                       class_weight="balanced", random_state=RANDOM_STATE)
    elif name == "random_forest":
        # max_samples / max_depth keep training time and RAM manageable
        model = RandomForestClassifier(n_estimators=200, max_depth=14, min_samples_leaf=50,
                                       max_features="sqrt", max_samples=0.3,
                                       class_weight="balanced_subsample",
                                       n_jobs=-1, random_state=RANDOM_STATE)
    elif name == "hist_gradient_boosting":
        # Early stopping on an internal 10% validation split of the training fold
        model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=1000,
                                               max_leaf_nodes=31, min_samples_leaf=100,
                                               early_stopping=True, validation_fraction=0.1,
                                               n_iter_no_change=30, scoring="roc_auc",
                                               random_state=RANDOM_STATE)
    else:
        raise ValueError(f"unknown model: {name}")
    return model.set_params(**params)


def build_pipeline(name: str, scaler: str = "quantile", **params) -> Pipeline:
    """Full pipeline: engineered features -> preprocessing -> classifier."""
    return Pipeline([
        ("features", FunctionTransformer(add_engineered_features)),
        ("preprocess", build_preprocessor(MODEL_PREPROCESSING[name], scaler=scaler)),
        ("model", build_estimator(name, **params)),
    ])
