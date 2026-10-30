"""Per-group calibration of the served models on the held-out test set (read-only).

Usage:
    python -m src.calibration_report               # -> reports/calibration_by_group.{csv,json}
    python -m src.calibration_report --overwrite   # replace existing result files

For the compact model and, if it has been trained, the application-only
fallback, each applicant is scored with that model's real inputs. Results are
reported overall, by CODE_GENDER and by age band (the same bands as the
fairness tables). Neither attribute is a model input. No model is trained or
modified.

Metrics per group:
  * observed rate vs mean predicted probability (calibration-in-the-large)
  * Brier score
  * ECE: expected calibration error over 10 quantile bins of the group's
    predictions (sum over bins of bin share x |mean predicted - observed|)
  * calibration slope and intercept: logistic regression of the outcome on
    logit(p). Perfect calibration gives slope 1 and intercept 0. A slope below 1
    means predictions are too extreme, above 1 too conservative.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import APP_METADATA_PATH, APP_MODEL_PATH, REPORTS_DIR
from src.predict import load_artifacts
from src.train import held_out_split, load_training_data

CSV_PATH = REPORTS_DIR / "calibration_by_group.csv"
JSON_PATH = REPORTS_DIR / "calibration_by_group.json"
N_BINS = 10
AGE_BINS, AGE_LABELS = [0, 30, 40, 50, 60, 120], ["<30", "30-39", "40-49", "50-59", "60+"]  # as in src/train.py


def calibration_stats(y: np.ndarray, p: np.ndarray) -> tuple[dict, dict]:
    bins = pd.qcut(p, N_BINS, labels=False, duplicates="drop")
    g = pd.DataFrame({"p": p, "y": y}).groupby(bins)
    table = pd.DataFrame({"n": g.size(), "mean_predicted": g["p"].mean(), "observed_rate": g["y"].mean()})
    ece = float((table["n"] / len(p) * (table["mean_predicted"] - table["observed_rate"]).abs()).sum())
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    recal = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
    stats = {"n": int(len(y)), "observed_rate": round(float(y.mean()), 4),
             "mean_predicted": round(float(p.mean()), 4),
             "predicted_minus_observed_pp": round(float(p.mean() - y.mean()) * 100, 2),
             "brier": round(float(np.mean((p - y) ** 2)), 4), "ece_10_bins": round(ece, 4),
             "calibration_slope": round(float(recal.coef_[0, 0]), 3),
             "calibration_intercept": round(float(recal.intercept_[0]), 3)}
    return stats, table.round(4).to_dict(orient="list")


def run() -> tuple[pd.DataFrame, dict]:
    compact, compact_meta = load_artifacts()
    models = {"compact_hist_gradient_boosting": (compact, compact_meta)}
    if APP_MODEL_PATH.exists() and APP_METADATA_PATH.exists():
        models["application_only_hist_gradient_boosting"] = (
            joblib.load(APP_MODEL_PATH), json.loads(APP_METADATA_PATH.read_text()))

    X, y, _ = load_training_data()
    _, X_test, _, y_test = held_out_split(X, y)
    del X
    y_test = y_test.to_numpy()
    groups = {"overall": pd.Series("all", index=X_test.index),
              "gender": X_test["CODE_GENDER"].astype(str),
              "age_band": pd.cut(-X_test["DAYS_BIRTH"] / 365.25, AGE_BINS, labels=AGE_LABELS).astype(str)}

    rows, bins, checks = [], {}, {}
    for name, (model, meta) in models.items():
        cols = [f["name"] for f in meta["features"]]
        p = model.predict_proba(X_test[cols])[:, 1]
        if name.startswith("compact"):
            saved_path = REPORTS_DIR / "test_predictions.parquet"
            if saved_path.exists():
                saved = pd.read_parquet(saved_path, columns=["SK_ID_CURR", "proba_compact"])
                checks[name] = bool((saved["SK_ID_CURR"].to_numpy() == X_test["SK_ID_CURR"].to_numpy()).all()
                                    and np.allclose(saved["proba_compact"].to_numpy(), p, atol=1e-9))
        for group_type, labels in groups.items():
            for group in sorted(labels.unique()):
                mask = (labels == group).to_numpy()
                stats, table = calibration_stats(y_test[mask], p[mask])
                rows.append({"model": name, "group_type": group_type, "group": group, **stats})
                bins[f"{name} | {group_type}={group}"] = table

    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "methodology": {
            "data": "held-out test split rebuilt exactly as in src/train.py",
            "inputs": "each model scored with its own real input values (nothing blanked)",
            "groups": "overall, CODE_GENDER, age band from DAYS_BIRTH (<30, 30-39, 40-49, 50-59, 60+)",
            "ece": f"{N_BINS} quantile bins of predicted probability within each group",
            "slope_intercept": "logistic regression of the outcome on logit(p), effectively unpenalised (C=1e6)",
            "reproduces_saved_test_predictions": checks or None,
            "note": "Descriptive only. Small groups produce noisier estimates.",
        },
        "summary": rows,
        "reliability_bins": bins,
    }
    return pd.DataFrame(rows), report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overwrite", action="store_true", help="replace existing result files")
    args = parser.parse_args()
    for path in (CSV_PATH, JSON_PATH):
        if path.exists() and not args.overwrite:
            raise SystemExit(f"{path} already exists; pass --overwrite to replace it.")
    table, report = run()
    table.to_csv(CSV_PATH, index=False)
    JSON_PATH.write_text(json.dumps(report, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))
    print(f"-> {CSV_PATH}\n-> {JSON_PATH}")
