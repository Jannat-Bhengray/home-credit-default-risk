"""Feature selection rules and row-level feature engineering.

`add_engineered_features` runs *inside* the scikit-learn Pipeline (through a
FunctionTransformer), so training, evaluation and the FastAPI service apply
exactly the same transformations to raw applicant data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (DAYS_EMPLOYED_SENTINEL, EXCLUDED_FEATURES, ID_COL,
                        KEEP_DESPITE_MISSING, MAX_MISSING_RATE,
                        NEAR_CONSTANT_RATE, TARGET_COL)

EXT_SOURCES = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
HISTORY_PREFIXES = ("BUREAU_", "PREV_", "POS_", "INST_", "CC_")


def _ratio(df: pd.DataFrame, num: str, den: str) -> pd.Series | None:
    """num / den if both columns are present, with inf -> NaN."""
    if num not in df or den not in df:
        return None
    return (df[num] / df[den]).replace([np.inf, -np.inf], np.nan)


def add_engineered_features(X: pd.DataFrame) -> pd.DataFrame:
    """Clean raw values and add domain features (stateless, row by row).

    Each feature is only created when its source columns exist, so the same
    function works for the full model and the compact (API) model.
    """
    X = X.copy()

    # Categorical columns -> plain object dtype with np.nan for missing values,
    # which keeps SimpleImputer / OneHotEncoder behaviour predictable.
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype(object).where(X[col].notna(), np.nan)

    if "DAYS_EMPLOYED" in X:
        # 365243 means "not employed" (mostly pensioners). Keep that information
        # as a flag and treat the number itself as missing.
        anomaly = X["DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL
        X["DAYS_EMPLOYED_ANOMALY"] = anomaly.astype("float32")
        X["DAYS_EMPLOYED"] = X["DAYS_EMPLOYED"].mask(anomaly, np.nan)
        X["EMPLOYED_YEARS"] = -X["DAYS_EMPLOYED"] / 365.25

    if "DAYS_BIRTH" in X:
        X["AGE_YEARS"] = -X["DAYS_BIRTH"] / 365.25
        if "DAYS_EMPLOYED" in X:
            X["EMPLOYED_TO_AGE_RATIO"] = _ratio(X, "DAYS_EMPLOYED", "DAYS_BIRTH")

    engineered = {
        "CREDIT_INCOME_RATIO": ("AMT_CREDIT", "AMT_INCOME_TOTAL"),
        "ANNUITY_INCOME_RATIO": ("AMT_ANNUITY", "AMT_INCOME_TOTAL"),
        "PAYMENT_RATE": ("AMT_ANNUITY", "AMT_CREDIT"),       # ~ 1 / loan term
        "CREDIT_GOODS_RATIO": ("AMT_CREDIT", "AMT_GOODS_PRICE"),
        "INCOME_PER_FAMILY_MEMBER": ("AMT_INCOME_TOTAL", "CNT_FAM_MEMBERS"),
    }
    for name, (num, den) in engineered.items():
        values = _ratio(X, num, den)
        if values is not None:
            X[name] = values

    present_ext = [c for c in EXT_SOURCES if c in X]
    if len(present_ext) >= 2:
        X["EXT_SOURCE_MEAN"] = X[present_ext].mean(axis=1)
        X["EXT_SOURCE_MIN"] = X[present_ext].min(axis=1)
        X["EXT_SOURCE_N_MISSING"] = X[present_ext].isna().sum(axis=1).astype("float32")

    return X


def select_feature_columns(X_train: pd.DataFrame,
                           missing_exempt_prefixes: tuple[str, ...] = ()) -> tuple[list[str], dict]:
    """Decide which raw columns become model inputs, using training data only.

    missing_exempt_prefixes: column families whose missingness is *structural*
    (e.g. CC_* is NaN because the applicant has no credit card) and which are
    therefore not dropped by the missing-rate rule.

    Returns the kept column list and a report of every dropped column + reason.
    """
    dropped: dict[str, str] = {}
    candidates = [c for c in X_train.columns if c not in (ID_COL, TARGET_COL)]

    for col in EXCLUDED_FEATURES:
        if col in candidates:
            dropped[col] = "protected attribute (kept only for fairness analysis)"

    # Building statistics come in _AVG / _MODE / _MEDI triplets that are
    # near-duplicates; keep _AVG only (when the _AVG twin exists).
    for col in candidates:
        for suffix in ("_MODE", "_MEDI"):
            if col.endswith(suffix) and col.replace(suffix, "_AVG") in X_train:
                dropped[col] = f"duplicate of {col.replace(suffix, '_AVG')}"

    missing = X_train[candidates].isna().mean()
    for col, rate in missing.items():
        exempt = col in KEEP_DESPITE_MISSING or col.startswith(missing_exempt_prefixes)
        if rate > MAX_MISSING_RATE and not exempt and col not in dropped:
            dropped[col] = f"{rate:.0%} missing"

    for col in candidates:
        if col in dropped:
            continue
        top_share = X_train[col].value_counts(normalize=True, dropna=False).iloc[0]
        if top_share > NEAR_CONSTANT_RATE:
            dropped[col] = f"near-constant ({top_share:.2%} one value)"

    kept = [c for c in candidates if c not in dropped]
    return kept, dropped


def is_history_feature(col: str) -> bool:
    """True for aggregated columns that come from the six history tables."""
    return col.startswith(HISTORY_PREFIXES)
