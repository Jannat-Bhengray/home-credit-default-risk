"""Stress test: the served compact model when credit-history inputs are missing.

Read-only evaluation. It loads the saved models/model.joblib unchanged, rebuilds
the exact held-out test split used by src/train.py (same cleaning, seed and
stratification) and scores it under several input conditions. No model is
trained or modified.

Usage:
    python -m src.stress_test               # -> reports/stress_test_missing_history.json
    python -m src.stress_test --overwrite   # replace an existing result file
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn

from src import evaluate as ev
from src.config import RANDOM_STATE, REPORTS_DIR, TEST_SIZE
from src.features import HISTORY_PREFIXES, is_history_feature
from src.predict import load_artifacts
from src.train import held_out_split, load_training_data

OUTPUT_PATH = REPORTS_DIR / "stress_test_missing_history.json"
SOURCE_NAMES = {"BUREAU_": "bureau", "PREV_": "previous_application", "POS_": "POS_CASH_balance",
                "INST_": "installments_payments", "CC_": "credit_card_balance"}


def _metrics(y, p, threshold) -> dict:
    m = ev.classification_metrics(y, p, threshold)
    out = {k: round(float(v), 4) for k, v in m.items() if k not in ("tp", "fp", "fn", "tn")}
    out.update({k: int(m[k]) for k in ("tp", "fp", "fn", "tn")})
    out.update(n=int(len(y)), flagged_rate=round(float((p >= threshold).mean()), 4),
               mean_predicted_probability=round(float(p.mean()), 4),
               observed_default_rate=round(float(np.mean(y)), 4))
    return out


def _change(p_new, p_ref, threshold) -> dict:
    diff = p_new - p_ref
    return {"median_abs_change": round(float(np.median(np.abs(diff))), 4),
            "mean_abs_change": round(float(np.abs(diff).mean()), 4),
            "p90_abs_change": round(float(np.quantile(np.abs(diff), 0.9)), 4),
            "share_abs_change_gt_0.05": round(float((np.abs(diff) > 0.05).mean()), 4),
            "share_probability_higher": round(float((diff > 0).mean()), 4),
            "share_predicted_class_changed": round(float(((p_new >= threshold) != (p_ref >= threshold)).mean()), 4)}


def _bands(p, threshold) -> np.ndarray:
    return np.where(p < threshold / 2, "low", np.where(p < threshold, "medium", "high"))


def run() -> dict:
    pipeline, metadata = load_artifacts()
    threshold = metadata["threshold"]
    features = metadata["features"]
    cols = [f["name"] for f in features]
    history = [c for c in cols if is_history_feature(c)]
    optional = [f["name"] for f in features if not f["required"]]

    # The same held-out test split as src/train.py
    X, y, _ = load_training_data()
    _, X_test, _, y_test = held_out_split(X, y)
    X_test = X_test[["SK_ID_CURR"] + cols].copy()
    del X
    y_test = y_test.to_numpy()

    def score(blank: list[str]) -> np.ndarray:
        Xs = X_test[cols].copy()
        Xs[blank] = np.nan
        return pipeline.predict_proba(Xs)[:, 1]

    p_ref = score([])

    # Sanity check: the unchanged model must reproduce the saved test predictions
    saved_path = REPORTS_DIR / "test_predictions.parquet"
    if saved_path.exists():
        saved = pd.read_parquet(saved_path, columns=["SK_ID_CURR", "proba_compact"])
        reproduced = bool((saved["SK_ID_CURR"].to_numpy() == X_test["SK_ID_CURR"].to_numpy()).all()
                          and np.allclose(saved["proba_compact"].to_numpy(), p_ref, atol=1e-9))
    else:
        reproduced = None

    conditions = {"as_trained": ("All 25 inputs with their real values (the reported test result).", [])}
    conditions["history_blanked_all"] = (
        f"All {len(history)} history aggregates set to missing; the 13 application inputs unchanged. "
        "Equivalent to an API request that omits every history field.", history)
    for prefix in HISTORY_PREFIXES:
        group = [c for c in history if c.startswith(prefix)]
        conditions[f"history_blanked_{SOURCE_NAMES[prefix]}"] = (
            f"Only the {len(group)} {SOURCE_NAMES[prefix]} aggregate(s) set to missing (partial history).", group)
    conditions["required_only"] = (
        f"Only the {len(cols) - len(optional)} required application fields kept; all {len(optional)} "
        "optional fields (5 application + 12 history) set to missing.", optional)

    results = {}
    for name, (description, blank) in conditions.items():
        p = p_ref if not blank else score(blank)
        entry = {"description": description, "blanked_features": blank, "metrics": _metrics(y_test, p, threshold)}
        if blank:
            entry["change_vs_as_trained"] = _change(p, p_ref, threshold)
        if name == "history_blanked_all":
            entry["risk_band_transitions"] = (pd.crosstab(pd.Series(_bands(p_ref, threshold), name="as_trained"),
                                                          pd.Series(_bands(p, threshold), name="blanked"))
                                              .to_dict(orient="index"))
            deciles = pd.qcut(p, 10, labels=False, duplicates="drop")
            entry["calibration_by_decile"] = (pd.DataFrame({"p": p, "y": y_test}).groupby(deciles)
                                              .agg(mean_predicted=("p", "mean"), observed_rate=("y", "mean"))
                                              .round(4).to_dict(orient="list"))
        results[name] = entry

    no_history = X_test[history].isna().all(axis=1).to_numpy()
    return {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "methodology": {
            "purpose": "Measure how the served compact model's predictions change when credit-history "
                       "inputs are unavailable, as happens when an API caller omits them.",
            "model": "models/model.joblib (unchanged; not retrained)",
            "model_trained_at_utc": metadata["trained_at_utc"],
            "sklearn_version": sklearn.__version__,
            "data": "held-out test split rebuilt exactly as in src/train.py "
                    f"(test_size={TEST_SIZE}, stratified, random_state={RANDOM_STATE})",
            "reproduces_saved_test_predictions": reproduced,
            "blanking": "blanked inputs are set to NaN; HistGradientBoosting routes NaN down the missing-value "
                        "branch learned in training, where NaN in a history aggregate meant 'no record in that table'",
            "threshold": threshold,
            "threshold_source": "metadata.json (F1-optimal on out-of-fold training predictions)",
            "risk_bands": "low < threshold/2 <= medium < threshold <= high",
            "caveat": "This evaluates the served model under missing inputs. It is not an evaluation of a model "
                      "trained on application data only; that would require a separate training experiment.",
        },
        "history_features": history,
        "test_applicants_with_no_history_at_all": {
            "n": int(no_history.sum()), "share": round(float(no_history.mean()), 4)},
        "conditions": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--overwrite", action="store_true", help="replace an existing result file")
    args = parser.parse_args()
    if OUTPUT_PATH.exists() and not args.overwrite:
        raise SystemExit(f"{OUTPUT_PATH} already exists; pass --overwrite to replace it.")
    report = run()
    OUTPUT_PATH.write_text(json.dumps(report, indent=2))
    for name, entry in report["conditions"].items():
        m = entry["metrics"]
        print(f"{name:<45} ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} F1={m['f1']:.3f} "
              f"flagged={m['flagged_rate']:.3f}")
    print(f"-> {OUTPUT_PATH}")
