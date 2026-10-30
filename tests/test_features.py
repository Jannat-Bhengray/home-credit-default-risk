"""Feature engineering, column selection and join cardinality."""
import numpy as np
import pandas as pd
import pytest

from src.config import DAYS_EMPLOYED_SENTINEL, ID_COL, PROCESSED_DIR
from src.data_processing import _safe_divide
from src.features import add_engineered_features, select_feature_columns


def test_engineered_features_and_sentinel_handling():
    df = pd.DataFrame({
        "DAYS_EMPLOYED": [-3652.5, DAYS_EMPLOYED_SENTINEL],
        "DAYS_BIRTH": [-10957.5, -21915.0],
        "AMT_CREDIT": [200_000.0, 100_000.0],
        "AMT_INCOME_TOTAL": [100_000.0, 0.0],      # zero income -> ratio NaN, not inf
        "AMT_ANNUITY": [10_000.0, 5_000.0],
    })
    out = add_engineered_features(df)
    assert out["DAYS_EMPLOYED_ANOMALY"].tolist() == [0.0, 1.0]
    assert np.isnan(out.loc[1, "DAYS_EMPLOYED"])
    assert out.loc[0, "EMPLOYED_YEARS"] == pytest.approx(10.0)
    assert out.loc[0, "AGE_YEARS"] == pytest.approx(30.0)
    assert out.loc[0, "CREDIT_INCOME_RATIO"] == pytest.approx(2.0)
    assert np.isnan(out.loc[1, "CREDIT_INCOME_RATIO"])
    assert out.loc[0, "PAYMENT_RATE"] == pytest.approx(0.05)
    assert df.loc[1, "DAYS_EMPLOYED"] == DAYS_EMPLOYED_SENTINEL  # input not mutated


def test_engineering_skips_features_when_sources_absent():
    out = add_engineered_features(pd.DataFrame({"EXT_SOURCE_2": [0.5]}))
    assert "CREDIT_INCOME_RATIO" not in out and "EXT_SOURCE_MEAN" not in out


def test_select_feature_columns_rules():
    n = 2000
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        ID_COL: np.arange(n), "TARGET": rng.integers(0, 2, n),
        "CODE_GENDER": rng.choice(["F", "M"], n),
        "APARTMENTS_AVG": rng.random(n), "APARTMENTS_MODE": rng.random(n),
        "APARTMENTS_MEDI": rng.random(n),
        "MOSTLY_MISSING": np.where(rng.random(n) < 0.9, np.nan, 1.0),
        "EXT_SOURCE_1": np.where(rng.random(n) < 0.9, np.nan, 0.5),   # kept on purpose
        "FLAG_CONSTANT": np.ones(n),
        "USEFUL": rng.random(n),
    })
    kept, dropped = select_feature_columns(df)
    assert set(kept) == {"APARTMENTS_AVG", "EXT_SOURCE_1", "USEFUL"}
    assert {"CODE_GENDER", "APARTMENTS_MODE", "APARTMENTS_MEDI", "MOSTLY_MISSING",
            "FLAG_CONSTANT"} <= set(dropped)


def test_safe_divide_returns_nan_for_zero_denominator():
    assert np.isnan(_safe_divide(np.array([1.0]), np.array([0.0]))[0])


def test_feature_table_has_one_row_per_applicant():
    path = PROCESSED_DIR / "features_train.parquet"
    if not path.exists():
        pytest.skip("feature table not built")
    ids = pd.read_parquet(path, columns=[ID_COL])[ID_COL]
    assert ids.is_unique
    assert len(ids) == 307_511  # same as application_train.csv
