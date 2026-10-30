"""Loading, cleaning and aggregating the Home Credit tables.

Table relationships (all history is relative to the current application):

    application_{train,test}  (1 row per SK_ID_CURR)
      |-- bureau               (N rows per SK_ID_CURR, key SK_ID_BUREAU)
      |     `-- bureau_balance (N monthly rows per SK_ID_BUREAU)
      |-- previous_application (N rows per SK_ID_CURR, key SK_ID_PREV)
      |-- POS_CASH_balance      (monthly rows per SK_ID_PREV / SK_ID_CURR)
      |-- installments_payments (one row per paid instalment)
      `-- credit_card_balance   (monthly rows per SK_ID_PREV / SK_ID_CURR)

Every child table is aggregated to exactly one row per SK_ID_CURR *before* it is
joined, so the final feature table keeps one row per applicant. No aggregation
uses TARGET, which prevents target leakage.

Memory strategy (the machine has ~8 GB RAM):
  * read only the needed columns (usecols) with compact dtypes (float32, int32);
  * read the two largest files in chunks;
  * process one table at a time, then free it (del + gc.collect());
  * cache each aggregate as Parquet so later runs skip the expensive work.
"""
from __future__ import annotations

import gc
import time

import numpy as np
import pandas as pd
import psutil

from src.config import (DAYS_EMPLOYED_SENTINEL, ID_COL, PROCESSED_DIR, RAW_DIR,
                        TARGET_COL)

CHUNK_SIZE = 2_000_000


# --------------------------------------------------------------------------- #
# Generic helpers
# --------------------------------------------------------------------------- #
def memory_mb() -> float:
    """Resident memory of the current process in MB (for progress logging)."""
    return psutil.Process().memory_info().rss / 1e6


def read_csv_chunked(filename: str, usecols: list[str], dtype: dict,
                     chunksize: int = CHUNK_SIZE) -> pd.DataFrame:
    """Read a large CSV chunk by chunk with compact dtypes.

    Parsing a 700 MB CSV in one go creates large temporary buffers; reading in
    chunks with explicit dtypes keeps peak memory close to the final size.
    """
    chunks = []
    for chunk in pd.read_csv(RAW_DIR / filename, usecols=usecols, dtype=dtype,
                             chunksize=chunksize):
        chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)


def _flatten_columns(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """Turn a (column, agg) MultiIndex into names like 'BUREAU_AMT_CREDIT_SUM_MEAN'."""
    df.columns = [f"{prefix}_{col}_{agg}".upper() for col, agg in df.columns]
    return df


def _safe_divide(a, b):
    """Element-wise a / b that returns NaN instead of inf when b == 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.asarray(a, dtype="float64") / np.asarray(b, dtype="float64")
    out[~np.isfinite(out)] = np.nan
    return out


def _cached(name: str, builder):
    """Return a cached Parquet aggregate, building and saving it if missing."""
    path = PROCESSED_DIR / f"{name}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    start = time.time()
    df = builder()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    gc.collect()
    print(f"  built {name:<22} shape={df.shape}  {time.time() - start:5.1f}s  "
          f"RSS={memory_mb():.0f} MB")
    return df


# --------------------------------------------------------------------------- #
# Main application table
# --------------------------------------------------------------------------- #
def load_application(split: str = "train") -> pd.DataFrame:
    """Load application_train.csv or application_test.csv (test has no TARGET)."""
    df = pd.read_csv(RAW_DIR / f"application_{split}.csv")
    float_cols = df.select_dtypes("float64").columns
    df[float_cols] = df[float_cols].astype("float32")
    return df


def clean_application_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove rows with genuinely invalid values and report what was removed.

    Only 4 rows have CODE_GENDER == 'XNA' (an undefined code). We do not drop
    rows for being outliers or for making the model look better.
    """
    report = {"rows_before": len(df)}
    invalid_gender = df["CODE_GENDER"].eq("XNA")
    df = df.loc[~invalid_gender].reset_index(drop=True)
    report["dropped_code_gender_xna"] = int(invalid_gender.sum())
    report["rows_after"] = len(df)
    assert df[ID_COL].is_unique, "SK_ID_CURR must be unique in the application table"
    return df, report


# --------------------------------------------------------------------------- #
# Child-table aggregations (each returns one row per SK_ID_CURR)
# --------------------------------------------------------------------------- #
def aggregate_bureau() -> pd.DataFrame:
    """Credit Bureau history: other lenders' credits, plus their monthly status."""
    # bureau_balance: 27M rows -> one row per SK_ID_BUREAU
    bb = read_csv_chunked(
        "bureau_balance.csv", usecols=["SK_ID_BUREAU", "MONTHS_BALANCE", "STATUS"],
        dtype={"SK_ID_BUREAU": "int32", "MONTHS_BALANCE": "int16", "STATUS": "category"})
    # STATUS: C=closed, X=unknown, 0=no DPD, 1..5=increasing days-past-due buckets
    dpd_level = pd.to_numeric(bb["STATUS"].astype("object"), errors="coerce")  # C/X -> NaN
    bb["IS_DPD"] = (dpd_level.fillna(0) > 0).astype("int8")
    bb["DPD_LEVEL"] = dpd_level.fillna(0).astype("int8")
    bb_agg = bb.groupby("SK_ID_BUREAU").agg(
        BB_MONTHS=("MONTHS_BALANCE", "size"),
        BB_DPD_SHARE=("IS_DPD", "mean"),
        BB_MAX_DPD_LEVEL=("DPD_LEVEL", "max"),
    )
    del bb, dpd_level
    gc.collect()

    bureau = pd.read_csv(RAW_DIR / "bureau.csv", dtype={"CREDIT_ACTIVE": "category"})
    bureau = bureau.merge(bb_agg, left_on="SK_ID_BUREAU", right_index=True,
                          how="left", validate="one_to_one")
    del bb_agg
    bureau["IS_ACTIVE"] = bureau["CREDIT_ACTIVE"].eq("Active").astype("int8")
    bureau["HAS_OVERDUE"] = (bureau["CREDIT_DAY_OVERDUE"] > 0).astype("int8")

    agg = bureau.groupby(ID_COL).agg({
        "SK_ID_BUREAU": ["count"],
        "IS_ACTIVE": ["sum", "mean"],
        "HAS_OVERDUE": ["sum"],
        "DAYS_CREDIT": ["min", "max", "mean"],
        "DAYS_CREDIT_ENDDATE": ["max", "mean"],
        "CREDIT_DAY_OVERDUE": ["max"],
        "AMT_CREDIT_MAX_OVERDUE": ["max"],
        "CNT_CREDIT_PROLONG": ["sum"],
        "AMT_CREDIT_SUM": ["sum", "mean"],
        "AMT_CREDIT_SUM_DEBT": ["sum", "mean"],
        "AMT_CREDIT_SUM_OVERDUE": ["sum"],
        "BB_DPD_SHARE": ["mean", "max"],
        "BB_MAX_DPD_LEVEL": ["max"],
        "BB_MONTHS": ["mean"],
    })
    agg = _flatten_columns(agg, "BUREAU").rename(
        columns={"BUREAU_SK_ID_BUREAU_COUNT": "BUREAU_COUNT"})
    agg["BUREAU_DEBT_CREDIT_RATIO"] = _safe_divide(
        agg["BUREAU_AMT_CREDIT_SUM_DEBT_SUM"], agg["BUREAU_AMT_CREDIT_SUM_SUM"])
    return agg.astype("float32")


def aggregate_previous_applications() -> pd.DataFrame:
    """Previous Home Credit applications (approved, refused, cancelled ...)."""
    cols = ["SK_ID_PREV", ID_COL, "NAME_CONTRACT_STATUS", "AMT_ANNUITY",
            "AMT_APPLICATION", "AMT_CREDIT", "AMT_DOWN_PAYMENT", "DAYS_DECISION",
            "CNT_PAYMENT", "DAYS_FIRST_DUE", "DAYS_LAST_DUE", "DAYS_TERMINATION"]
    prev = pd.read_csv(RAW_DIR / "previous_application.csv", usecols=cols,
                       dtype={"NAME_CONTRACT_STATUS": "category"})
    # 365243 is a "not applicable" sentinel in the DAYS_* columns of this table
    for col in ["DAYS_FIRST_DUE", "DAYS_LAST_DUE", "DAYS_TERMINATION"]:
        prev[col] = prev[col].replace(DAYS_EMPLOYED_SENTINEL, np.nan)
    prev["IS_APPROVED"] = prev["NAME_CONTRACT_STATUS"].eq("Approved").astype("int8")
    prev["IS_REFUSED"] = prev["NAME_CONTRACT_STATUS"].eq("Refused").astype("int8")
    # Did the client get less than they asked for?
    prev["CREDIT_TO_APPLICATION"] = _safe_divide(prev["AMT_CREDIT"], prev["AMT_APPLICATION"])

    agg = prev.groupby(ID_COL).agg({
        "SK_ID_PREV": ["count"],
        "IS_APPROVED": ["sum", "mean"],
        "IS_REFUSED": ["sum", "mean"],
        "AMT_ANNUITY": ["mean", "max"],
        "AMT_APPLICATION": ["mean", "max"],
        "AMT_CREDIT": ["mean", "max"],
        "AMT_DOWN_PAYMENT": ["mean"],
        "CREDIT_TO_APPLICATION": ["mean", "min"],
        "DAYS_DECISION": ["min", "max", "mean"],
        "CNT_PAYMENT": ["mean", "sum"],
        "DAYS_LAST_DUE": ["max"],
        "DAYS_TERMINATION": ["max"],
    })
    agg = _flatten_columns(agg, "PREV").rename(columns={
        "PREV_SK_ID_PREV_COUNT": "PREV_COUNT",
        "PREV_IS_REFUSED_MEAN": "PREV_REFUSAL_RATE",
        "PREV_IS_APPROVED_MEAN": "PREV_APPROVAL_RATE"})
    return agg.astype("float32")


def aggregate_pos_cash() -> pd.DataFrame:
    """Monthly snapshots of previous POS (point-of-sale) and cash loans."""
    pos = read_csv_chunked(
        "POS_CASH_balance.csv",
        usecols=[ID_COL, "MONTHS_BALANCE", "CNT_INSTALMENT", "CNT_INSTALMENT_FUTURE",
                 "SK_DPD", "SK_DPD_DEF"],
        dtype={ID_COL: "int32", "MONTHS_BALANCE": "int16", "CNT_INSTALMENT": "float32",
               "CNT_INSTALMENT_FUTURE": "float32", "SK_DPD": "int32", "SK_DPD_DEF": "int32"})
    pos["HAS_DPD"] = (pos["SK_DPD"] > 0).astype("int8")
    agg = pos.groupby(ID_COL).agg({
        "MONTHS_BALANCE": ["size", "min"],
        "CNT_INSTALMENT": ["mean"],
        "CNT_INSTALMENT_FUTURE": ["mean"],
        "SK_DPD": ["max", "mean"],
        "SK_DPD_DEF": ["max", "mean"],
        "HAS_DPD": ["mean"],
    })
    agg = _flatten_columns(agg, "POS").rename(columns={"POS_MONTHS_BALANCE_SIZE": "POS_COUNT"})
    return agg.astype("float32")


def aggregate_installments() -> pd.DataFrame:
    """Repayment history: how late and how much of each instalment was paid."""
    inst = read_csv_chunked(
        "installments_payments.csv",
        usecols=[ID_COL, "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT", "AMT_INSTALMENT", "AMT_PAYMENT"],
        dtype={ID_COL: "int32", "DAYS_INSTALMENT": "float32", "DAYS_ENTRY_PAYMENT": "float32",
               "AMT_INSTALMENT": "float32", "AMT_PAYMENT": "float32"})
    # Positive = paid after the due date; negative = paid early
    inst["DAYS_LATE"] = (inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]).clip(lower=0)
    inst["DAYS_EARLY"] = (inst["DAYS_INSTALMENT"] - inst["DAYS_ENTRY_PAYMENT"]).clip(lower=0)
    inst["IS_LATE"] = (inst["DAYS_LATE"] > 0).astype("int8")
    inst["PAYMENT_RATIO"] = _safe_divide(inst["AMT_PAYMENT"], inst["AMT_INSTALMENT"])
    inst["IS_UNDERPAID"] = (inst["AMT_PAYMENT"] < inst["AMT_INSTALMENT"]).astype("int8")
    inst["PAYMENT_SHORTFALL"] = (inst["AMT_INSTALMENT"] - inst["AMT_PAYMENT"]).clip(lower=0)
    inst = inst.drop(columns=["DAYS_ENTRY_PAYMENT"])

    agg = inst.groupby(ID_COL).agg({
        "DAYS_INSTALMENT": ["size", "min"],
        "DAYS_LATE": ["max", "mean", "sum"],
        "DAYS_EARLY": ["mean"],
        "IS_LATE": ["mean"],
        "PAYMENT_RATIO": ["mean", "min"],
        "IS_UNDERPAID": ["mean"],
        "PAYMENT_SHORTFALL": ["sum", "max"],
        "AMT_PAYMENT": ["sum", "mean"],
        "AMT_INSTALMENT": ["mean"],
    })
    agg = _flatten_columns(agg, "INST").rename(columns={
        "INST_DAYS_INSTALMENT_SIZE": "INST_COUNT",
        "INST_IS_LATE_MEAN": "INST_LATE_SHARE",
        "INST_IS_UNDERPAID_MEAN": "INST_UNDERPAID_SHARE"})
    return agg.astype("float32")


def aggregate_credit_card() -> pd.DataFrame:
    """Monthly credit-card balances: utilisation, drawings and delinquency."""
    cols = [ID_COL, "MONTHS_BALANCE", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL",
            "AMT_DRAWINGS_CURRENT", "AMT_PAYMENT_TOTAL_CURRENT",
            "AMT_INST_MIN_REGULARITY", "CNT_DRAWINGS_CURRENT", "SK_DPD", "SK_DPD_DEF"]
    cc = read_csv_chunked("credit_card_balance.csv", usecols=cols,
                          dtype={c: "float32" for c in cols if c != ID_COL} | {ID_COL: "int32"})
    cc["UTILIZATION"] = _safe_divide(cc["AMT_BALANCE"], cc["AMT_CREDIT_LIMIT_ACTUAL"])
    cc["PAID_BELOW_MIN"] = (cc["AMT_PAYMENT_TOTAL_CURRENT"] < cc["AMT_INST_MIN_REGULARITY"]).astype("int8")
    agg = cc.groupby(ID_COL).agg({
        "MONTHS_BALANCE": ["size"],
        "AMT_BALANCE": ["mean", "max"],
        "AMT_CREDIT_LIMIT_ACTUAL": ["mean", "max"],
        "UTILIZATION": ["mean", "max"],
        "AMT_DRAWINGS_CURRENT": ["mean"],
        "CNT_DRAWINGS_CURRENT": ["mean"],
        "PAID_BELOW_MIN": ["mean"],
        "SK_DPD": ["max", "mean"],
        "SK_DPD_DEF": ["max"],
    })
    agg = _flatten_columns(agg, "CC").rename(columns={"CC_MONTHS_BALANCE_SIZE": "CC_COUNT"})
    return agg.astype("float32")


AGGREGATORS = {
    "agg_bureau": aggregate_bureau,
    "agg_previous": aggregate_previous_applications,
    "agg_pos_cash": aggregate_pos_cash,
    "agg_installments": aggregate_installments,
    "agg_credit_card": aggregate_credit_card,
}

# Count columns where "no rows in the child table" truly means zero.
# Ratios/means stay NaN (unknown) and are imputed later inside the Pipeline.
COUNT_COLUMNS = ["BUREAU_COUNT", "PREV_COUNT", "POS_COUNT", "INST_COUNT", "CC_COUNT"]


# --------------------------------------------------------------------------- #
# Final feature table
# --------------------------------------------------------------------------- #
def build_feature_table(split: str = "train", rebuild: bool = False) -> pd.DataFrame:
    """Application table + all history aggregates, one row per SK_ID_CURR.

    The result is cached to data/processed/features_<split>.parquet.
    """
    out_path = PROCESSED_DIR / f"features_{split}.parquet"
    if out_path.exists() and not rebuild:
        return pd.read_parquet(out_path)

    print(f"Building feature table for '{split}' (RSS={memory_mb():.0f} MB)")
    app = load_application(split)
    n_rows = len(app)
    for name, builder in AGGREGATORS.items():
        agg = _cached(name, builder)
        app = app.merge(agg, left_on=ID_COL, right_index=True, how="left",
                        validate="one_to_one")
        assert len(app) == n_rows, f"join with {name} changed the row count"
        del agg
        gc.collect()

    for col in COUNT_COLUMNS:
        app[col] = app[col].fillna(0)
    assert app[ID_COL].is_unique
    if split == "train":
        assert app[TARGET_COL].notna().all()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    app.to_parquet(out_path)
    print(f"Saved {out_path.name}: shape={app.shape}  RSS={memory_mb():.0f} MB")
    return app


if __name__ == "__main__":
    for s in ("train", "test"):
        build_feature_table(s, rebuild=True)
