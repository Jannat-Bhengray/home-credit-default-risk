"""Train the application-only fallback model (no credit-history inputs).

Usage (from the project root, after `python -m src.train`):
    python -m src.train_application_model

Why: 12 of the served compact model's 25 inputs are credit-history aggregates.
When a request carries none of them, the compact model sees an input pattern
that was rare in training (0.7% of applicants). This script trains a model on
application inputs only, for that case.

It reuses the compact model's tuned HistGradientBoosting settings (no new
search), the same cleaning, the same held-out test split and the same CV folds.
Feature choices use training data only. The served fallback uses the 13
application inputs that the API schema already accepts. That choice was fixed
before looking at test results, because the API doesn't collect other fields.
A wider top-25 application-only variant is cross-validated and test-evaluated
for comparison only.

Writes new files only. The existing models, metadata and reports are left as they are:
    models/application_model.joblib, models/application_metadata.json
    reports/application_model_experiments.csv, reports/application_model_evaluation.json
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, train_test_split

from src import evaluate as ev
from src.config import (APP_METADATA_PATH, APP_MODEL_PATH, CV_FOLDS, LABEL_MAPPING,
                        N_COMPACT_FEATURES, RANDOM_STATE, REPORTS_DIR, TARGET_COL)
from src.features import is_history_feature, select_feature_columns
from src.pipeline import build_pipeline
from src.predict import load_artifacts
from src.train import (build_feature_metadata, cross_validate_model, held_out_split, load_checkpoint,
                       load_training_data, log, save_checkpoint)

EXPERIMENTS_PATH = REPORTS_DIR / "application_model_experiments.csv"
EVALUATION_PATH = REPORTS_DIR / "application_model_evaluation.json"
MODEL_NAME = "application_only_hist_gradient_boosting"


def _metrics(y, p, threshold) -> dict:
    m = ev.classification_metrics(y, p, threshold)
    return {**{k: (int(v) if k in ("tp", "fp", "fn", "tn") else round(float(v), 4)) for k, v in m.items()},
            "n": int(len(y)), "flagged_rate": round(float((p >= threshold).mean()), 4),
            "mean_predicted_probability": round(float(np.mean(p)), 4),
            "observed_default_rate": round(float(np.mean(y)), 4)}


def _blank(X: pd.DataFrame, cols: list[str], blank: list[str]) -> pd.DataFrame:
    Xs = X[cols].copy()
    Xs[[c for c in blank if c in cols]] = np.nan
    return Xs


def main() -> None:
    for path in (APP_MODEL_PATH, APP_METADATA_PATH, EXPERIMENTS_PATH, EVALUATION_PATH):
        if path.exists():
            raise SystemExit(f"{path} already exists; delete it first to retrain the fallback model.")
    t0 = time.time()
    compact_model, compact_meta = load_artifacts()
    best_params = compact_meta["best_params"]
    compact_cols = [f["name"] for f in compact_meta["features"]]
    history = [c for c in compact_cols if is_history_feature(c)]
    schema_cols = [c for c in compact_cols if not is_history_feature(c)]   # the 13 API application inputs
    required = [f["name"] for f in compact_meta["features"] if f["required"]]
    ext_sources = [c for c in schema_cols if c.startswith("EXT_SOURCE_")]

    X, y, _ = load_training_data()
    X_train, X_test, y_train, y_test = held_out_split(X, y)
    del X
    all_cols, _ = select_feature_columns(X_train)
    app_cols = [c for c in all_cols if not is_history_feature(c)]
    log(f"train={X_train.shape} test={X_test.shape} application columns={len(app_cols)} "
        f"API application inputs={len(schema_cols)}")

    # Wider comparison variant: top 25 application columns by permutation importance,
    # measured on a validation split of the TRAINING data (as in src/train.py).
    label = f"application_permutation_importance_{len(app_cols)}"
    cached, _ = load_checkpoint(label)
    if cached is None:
        X_fit, X_val, y_fit, y_val = train_test_split(X_train[app_cols], y_train, test_size=0.2,
                                                      stratify=y_train, random_state=RANDOM_STATE)
        selector = build_pipeline("hist_gradient_boosting", **best_params).fit(X_fit, y_fit)
        X_val_s, _, y_val_s, _ = train_test_split(X_val, y_val, train_size=20_000, stratify=y_val,
                                                  random_state=RANDOM_STATE)
        perm = permutation_importance(selector, X_val_s, y_val_s, scoring="roc_auc", n_repeats=3,
                                      random_state=RANDOM_STATE, n_jobs=1)
        cached = {"feature": app_cols, "importance_mean": perm.importances_mean.tolist()}
        save_checkpoint(label, cached)
    importance = pd.DataFrame(cached).sort_values("importance_mean", ascending=False)
    top_app_cols = importance["feature"].head(N_COMPACT_FEATURES).tolist()
    log(f"top {N_COMPACT_FEATURES} application columns: {top_app_cols}")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    candidates = {
        "served": (f"application-only | hist_gradient_boosting | {len(schema_cols)} API application inputs", schema_cols),
        "top25": (f"application-only | hist_gradient_boosting | top {len(top_app_cols)} of {len(app_cols)} application inputs", top_app_cols),
        "all": (f"application-only | hist_gradient_boosting | tuned | all {len(app_cols)} application inputs", app_cols),
    }
    experiments, oofs = [], {}
    for key, (label, cols) in candidates.items():
        summary, oof = load_checkpoint(label)
        if summary is None or oof is None:
            summary, oof = cross_validate_model(
                lambda: build_pipeline("hist_gradient_boosting", **best_params), X_train[cols], y_train, cv)
            save_checkpoint(label, summary, oof)
        oofs[key] = oof
        experiments.append({"experiment": label, "model": "hist_gradient_boosting", "n_input_features": len(cols),
                            **summary})
        log(f"{label:<75} CV ROC-AUC={summary['cv_roc_auc_mean']:.4f} ± {summary['cv_roc_auc_std']:.4f} "
            f"PR-AUC={summary['cv_pr_auc_mean']:.4f}")
    pd.DataFrame(experiments).to_csv(EXPERIMENTS_PATH, index=False)

    served = experiments[0]
    threshold = served["oof_threshold"]
    costs = ev.cost_curve(y_train, oofs["served"])
    cost_threshold = float(costs.loc[costs["cost_per_applicant"].idxmin(), "threshold"])

    # Refit on the full training set; evaluate once on the held-out test set
    app_model = build_pipeline("hist_gradient_boosting", **best_params).fit(X_train[schema_cols], y_train)
    top_model = build_pipeline("hist_gradient_boosting", **best_params).fit(X_train[top_app_cols], y_train)
    yt = y_test.to_numpy()
    compact_threshold = compact_meta["threshold"]
    optional_app = [c for c in schema_cols if c not in required]

    def app_p(blank=()):
        return app_model.predict_proba(_blank(X_test, schema_cols, list(blank)))[:, 1]

    def compact_p(blank=()):
        return compact_model.predict_proba(_blank(X_test, compact_cols, list(blank)))[:, 1]

    p_app = app_p()
    p_compact_blanked = compact_p(history)
    conditions = {
        "no_history__application_inputs_given": {
            "description": f"Request with the {len(schema_cols)} application inputs and no history fields.",
            "application_only_model": _metrics(yt, p_app, threshold),
            "compact_model_history_blanked": _metrics(yt, p_compact_blanked, compact_threshold),
            f"application_only_top{len(top_app_cols)}_variant (needs fields the API doesn't collect)":
                _metrics(yt, top_model.predict_proba(X_test[top_app_cols])[:, 1], experiments[1]["oof_threshold"]),
        },
        "no_history__no_external_scores": {
            "description": f"No history and no {', '.join(ext_sources)}; the other application inputs given.",
            "application_only_model": _metrics(yt, app_p(ext_sources), threshold),
            "compact_model": _metrics(yt, compact_p(history + ext_sources), compact_threshold),
        },
        "required_only": {
            "description": f"Only the {len(required)} required fields; all other inputs missing.",
            "application_only_model": _metrics(yt, app_p(optional_app), threshold),
            "compact_model": _metrics(yt, compact_p(history + optional_app), compact_threshold),
        },
        "history_given__no_external_scores": {
            "description": "All history fields given, external scores missing (compact model only).",
            "compact_model": _metrics(yt, compact_p(ext_sources), compact_threshold),
        },
    }
    no_history = X_test[history].isna().all(axis=1).to_numpy()
    conditions["genuinely_no_history_applicants"] = {
        "description": f"The {int(no_history.sum())} test applicants with no value in any history input.",
        "application_only_model": _metrics(yt[no_history], p_app[no_history], threshold),
        "compact_model": _metrics(yt[no_history], compact_p()[no_history], compact_threshold),
    }
    deciles = pd.qcut(p_app, 10, labels=False, duplicates="drop")
    calibration = (pd.DataFrame({"p": p_app, "y": yt}).groupby(deciles)
                   .agg(mean_predicted=("p", "mean"), observed_rate=("y", "mean")).round(4).to_dict(orient="list"))

    # Reliability levels the API reports, each backed by a test-set measurement above
    auc = lambda cond, model: conditions[cond][model]["roc_auc"]  # noqa: E731
    reliability_levels = {
        "standard": {"when": "at least one history field and at least one external score provided",
                     "scored_by": compact_meta["model_name"],
                     "test_roc_auc": round(compact_meta["test_metrics"][compact_meta["model_name"]]["roc_auc"], 4)},
        "reduced": {"when": "no history field provided, at least one external score provided",
                    "scored_by": MODEL_NAME,
                    "test_roc_auc": auc("no_history__application_inputs_given", "application_only_model")},
        "low": {"when": f"none of {', '.join(ext_sources)} provided",
                "scored_by": f"{compact_meta['model_name']} if history is provided, otherwise {MODEL_NAME}",
                "test_roc_auc_with_history": auc("history_given__no_external_scores", "compact_model"),
                "test_roc_auc_without_history": auc("no_history__no_external_scores", "application_only_model")},
    }

    joblib.dump(app_model, APP_MODEL_PATH, compress=3)
    metadata = {
        "model_name": MODEL_NAME,
        "role": "fallback for requests without any credit-history field",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "pandas_version": pd.__version__,
        "random_state": RANDOM_STATE,
        "target": compact_meta["target"],
        "threshold": threshold,
        "threshold_selection": "maximises F1 on out-of-fold training predictions",
        "cost_optimal_threshold": cost_threshold,
        "risk_bands": {"low": [0.0, threshold / 2], "medium": [threshold / 2, threshold],
                       "high": [threshold, 1.0]},
        "best_params": best_params,
        "best_params_source": "reused from the compact model (models/metadata.json); not re-tuned",
        "features": build_feature_metadata(X_train, schema_cols),
        "train_rows": len(X_train), "test_rows": len(X_test),
        "cv": served,
        "test_metrics": conditions["no_history__application_inputs_given"]["application_only_model"],
        "reliability_levels": reliability_levels,
    }
    APP_METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=float))
    EVALUATION_PATH.write_text(json.dumps({
        "created_utc": metadata["trained_at_utc"],
        "methodology": {
            "training": "HistGradientBoosting with the compact model's tuned settings, fitted on the same "
                        f"{len(X_train):,} training rows; {CV_FOLDS}-fold stratified CV with the same folds",
            "feature_choice": f"served fallback = the {len(schema_cols)} application inputs of the API schema "
                              "(fixed in advance); comparison variant = top 25 of the application columns by "
                              "permutation importance on a training-only validation split",
            "threshold": "F1-optimal on the fallback's own out-of-fold predictions",
            "test_set": f"the same held-out split ({len(X_test):,} rows) used for every reported test metric",
            "missing_inputs": "simulated by setting the inputs to NaN, as an omitted API field becomes",
            "label_column": TARGET_COL, "label_mapping": LABEL_MAPPING,
        },
        "cv_experiments": experiments,
        "top_application_features": top_app_cols,
        "thresholds": {"application_only_model": threshold, "compact_model": compact_threshold},
        "test_conditions": conditions,
        "reliability_levels": reliability_levels,
        "application_only_calibration_by_decile": calibration,
    }, indent=2, default=float))
    for name, cond in conditions.items():
        for model, m in cond.items():
            if isinstance(m, dict):
                log(f"TEST {name:<40} {model[:45]:<45} ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} "
                    f"F1={m['f1']:.3f} n={m['n']}")
    log(f"saved {APP_MODEL_PATH.name}, {APP_METADATA_PATH.name}  total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
