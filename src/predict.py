"""Load the saved pipeline once and score new applicants.

Usage:
    python -m src.predict                     # score application_test (unlabelled)
    python -m src.predict --input my.csv --output preds.csv

The model estimates the probability of PAYMENT DIFFICULTIES (TARGET = 1).
It is a risk estimate for learning purposes, not a lending decision.
"""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (APP_METADATA_PATH, APP_MODEL_PATH, ID_COL, LABEL_MAPPING, METADATA_PATH,
                        MODEL_PATH, PROCESSED_DIR, REPORTS_DIR)
from src.features import is_history_feature


@lru_cache(maxsize=1)
def load_artifacts(model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH):
    """Load (pipeline, metadata) once per process; raises FileNotFoundError if missing."""
    if not Path(model_path).exists() or not Path(metadata_path).exists():
        raise FileNotFoundError(
            f"Model artifacts not found ({model_path}). Train first: python -m src.train")
    pipeline = joblib.load(model_path)
    metadata = json.loads(Path(metadata_path).read_text())
    return pipeline, metadata


@lru_cache(maxsize=1)
def load_fallback_artifacts():
    """(pipeline, metadata) of the application-only fallback, or None if unavailable.

    The fallback is optional: without it, every request is scored by the compact model.
    """
    try:
        return joblib.load(APP_MODEL_PATH), json.loads(APP_METADATA_PATH.read_text())
    except (OSError, ValueError, EOFError):  # missing or unreadable artifact
        return None


def prepare_input(records: list[dict], metadata: dict,
                  strict: bool = True) -> tuple[pd.DataFrame, list[list[str]]]:
    """Build a DataFrame with exactly the trained columns, in the trained order.

    * missing optional fields -> NaN (imputed inside the pipeline)
    * missing required fields -> ValueError when strict (API), otherwise NaN
      plus a warning (batch scoring of real files, where e.g. AMT_ANNUITY is
      occasionally blank)
    * unseen categories are allowed (the encoder maps them to "infrequent"),
      but a warning is returned so the caller knows.
    """
    features = metadata["features"]
    rows, warnings = [], []
    for record in records:
        row, row_warnings = {}, []
        for f in features:
            value = record.get(f["name"])
            if value is None:
                if f["required"] and strict:
                    raise ValueError(f"missing required field: {f['name']}")
                if f["required"]:
                    row_warnings.append(f"required field {f['name']} missing: imputed")
                row[f["name"]] = np.nan
            elif f["type"] == "numeric":
                row[f["name"]] = float(value)
            else:
                value = str(value)
                if value not in f["categories"]:
                    row_warnings.append(f"unseen category for {f['name']}: treated as 'infrequent'")
                row[f["name"]] = value
        rows.append(row)
        warnings.append(row_warnings)

    df = pd.DataFrame(rows, columns=[f["name"] for f in features])
    for f in features:
        if f["type"] == "numeric":
            df[f["name"]] = df[f["name"]].astype("float64")
        else:
            df[f["name"]] = df[f["name"]].astype(object)
    return df, warnings


def missing_history_warning(record: dict, metadata: dict) -> str | None:
    """Warning naming the credit-history inputs a request did not provide (None if all given).

    Omitted history is scored as "no record in that table", which can change the
    prediction substantially (see reports/stress_test_missing_history.json).
    """
    history = [f["name"] for f in metadata["features"] if is_history_feature(f["name"])]
    missing = [name for name in history if record.get(name) is None]
    if not missing:
        return None
    count = f"all {len(history)}" if len(missing) == len(history) else f"{len(missing)} of {len(history)}"
    return (f"credit-history fields not provided ({count}): {', '.join(missing)}. "
            "They are scored as 'no record in that history table', so the prediction may differ "
            "substantially from one made with the applicant's actual history.")


def assess_reliability(record: dict, metadata: dict, fallback, routed: bool) -> tuple[str, list[str]]:
    """Reliability level of a served score plus the warnings that explain it.

    standard: some history and an external score were given (compact model)
    reduced:  no history field was given (application-only fallback model)
    low:      no external score was given, whichever model scored it
    The test ROC-AUC for each level comes from models/application_metadata.json.
    """
    history = [f["name"] for f in metadata["features"] if is_history_feature(f["name"])]
    ext_sources = [f["name"] for f in metadata["features"] if f["name"].startswith("EXT_SOURCE_")]
    levels = fallback[1].get("reliability_levels", {}) if fallback else {}
    standard_auc = levels.get("standard", {}).get("test_roc_auc")
    has_history = any(record.get(name) is not None for name in history)
    messages = []
    if routed:
        level, auc = "reduced", levels.get("reduced", {}).get("test_roc_auc")
        detail = f" (test ROC-AUC {auc}, against {standard_auc} for the compact model with history)" if auc else ""
        messages.append("no credit-history field provided: scored with the application-only fallback "
                        f"model{detail}. Supply the history fields if the applicant has a credit history.")
    else:
        level = "standard" if has_history else "reduced"
        if (message := missing_history_warning(record, metadata)) is not None:
            messages.append(message)
    if ext_sources and not any(record.get(name) is not None for name in ext_sources):
        level = "low"
        auc = levels.get("low", {}).get("test_roc_auc_with_history" if has_history else "test_roc_auc_without_history")
        detail = f" (test ROC-AUC {auc} for this input pattern, against {standard_auc} with full inputs)" if auc else ""
        messages.append(f"no external credit score ({', '.join(ext_sources)}) provided: reliability is low"
                        f"{detail}. Treat this score as a rough indication only.")
    return level, messages


def risk_band(probability: float, metadata: dict) -> str:
    for band, (low, high) in metadata["risk_bands"].items():
        if low <= probability < high:
            return band
    return "high"


def predict(records: list[dict], strict: bool = True, serving: bool = False) -> list[dict]:
    """Score applicants; returns one result dict per input record.

    serving=True is the API mode. Records without any history field are scored by
    the application-only fallback model, if one is trained. Each result also gets
    the scoring model's name, a reliability level and explanatory warnings. Batch
    scoring leaves it off: NaN history in a real data file means the applicant
    genuinely has no record, which the compact model was trained on.
    """
    pipeline, metadata = load_artifacts()
    fallback = load_fallback_artifacts() if serving else None
    history = [f["name"] for f in metadata["features"] if is_history_feature(f["name"])]
    routed = [fallback is not None and all(r.get(name) is None for name in history) for r in records]

    results: list[dict | None] = [None] * len(records)
    routes = [(False, (pipeline, metadata))] + ([(True, fallback)] if fallback is not None else [])
    for use_fallback, (pipe, meta) in routes:
        idx = [i for i, r in enumerate(routed) if r == use_fallback]
        if not idx:
            continue
        X, warnings = prepare_input([records[i] for i in idx], meta, strict=strict)
        threshold = meta["threshold"]
        for i, p, w in zip(idx, pipe.predict_proba(X)[:, 1], warnings):
            predicted_class = int(p >= threshold)
            results[i] = {
                "default_probability": round(float(p), 6),
                "predicted_class": predicted_class,
                "predicted_label": LABEL_MAPPING[predicted_class],
                "risk_band": risk_band(float(p), meta),
                "threshold": round(float(threshold), 6),
                "warnings": w,
            }
            if serving:
                level, messages = assess_reliability(records[i], metadata, fallback, use_fallback)
                results[i]["warnings"].extend(messages)
                results[i].update(model_name=meta["model_name"], reliability=level)
    return results


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Batch scoring for a DataFrame of raw application/feature columns."""
    _, metadata = load_artifacts()
    cols = [f["name"] for f in metadata["features"]]
    records = df[cols].astype(object).where(df[cols].notna(), None).to_dict("records")
    results = predict(records, strict=False)
    out = pd.DataFrame(results).drop(columns=["warnings"])
    out["n_warnings"] = [len(r["warnings"]) for r in results]
    if ID_COL in df:
        out.insert(0, ID_COL, df[ID_COL].values)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=PROCESSED_DIR / "features_test.parquet",
                        help="CSV or Parquet with the model's input columns")
    parser.add_argument("--output", type=Path, default=REPORTS_DIR / "application_test_predictions.csv")
    args = parser.parse_args()
    data = pd.read_parquet(args.input) if args.input.suffix == ".parquet" else pd.read_csv(args.input)
    scored = score_dataframe(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output, index=False)
    print(f"Scored {len(scored):,} applicants -> {args.output}")
    print(scored["risk_band"].value_counts().to_string())
