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

from src.config import ID_COL, LABEL_MAPPING, METADATA_PATH, MODEL_PATH, PROCESSED_DIR, REPORTS_DIR


@lru_cache(maxsize=1)
def load_artifacts(model_path: Path = MODEL_PATH, metadata_path: Path = METADATA_PATH):
    """Load (pipeline, metadata) once per process; raises FileNotFoundError if missing."""
    if not Path(model_path).exists() or not Path(metadata_path).exists():
        raise FileNotFoundError(
            f"Model artifacts not found ({model_path}). Train first: python -m src.train")
    pipeline = joblib.load(model_path)
    metadata = json.loads(Path(metadata_path).read_text())
    return pipeline, metadata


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


def risk_band(probability: float, metadata: dict) -> str:
    for band, (low, high) in metadata["risk_bands"].items():
        if low <= probability < high:
            return band
    return "high"


def predict(records: list[dict], strict: bool = True) -> list[dict]:
    """Score applicants; returns one result dict per input record."""
    pipeline, metadata = load_artifacts()
    X, warnings = prepare_input(records, metadata, strict=strict)
    probabilities = pipeline.predict_proba(X)[:, 1]
    threshold = metadata["threshold"]
    results = []
    for p, w in zip(probabilities, warnings):
        predicted_class = int(p >= threshold)
        results.append({
            "default_probability": round(float(p), 6),
            "predicted_class": predicted_class,
            "predicted_label": LABEL_MAPPING[predicted_class],
            "risk_band": risk_band(float(p), metadata),
            "threshold": round(float(threshold), 6),
            "warnings": w,
        })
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
