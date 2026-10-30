"""Train, compare, tune and save the Home Credit default-risk models.

Usage (from the project root):
    python -m src.train            # full run (~1 hour on a laptop)
    python -m src.train --quick    # small sample, for a fast smoke test

Workflow
  1. Load the cached feature table (application + aggregated history tables).
  2. Stratified 80/20 split -> the 20% test set is not touched until step 7.
  3. Choose feature columns from training data only.
  4. Compare baseline models with stratified K-fold cross-validation.
  5. Tune the two most promising models (RandomizedSearchCV / GridSearchCV).
  6. Select a compact ~25-feature input set with permutation importance on a
     validation split carved out of the training data, and cross-validate it.
  7. Refit the final models on the full training set, evaluate ONCE on test.
  8. Save the pipelines (joblib), metadata, metrics, plots and fairness tables.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV,
                                     StratifiedKFold, train_test_split)

from src import evaluate as ev
from src.config import (CV_FOLDS, FIGURES_DIR, FULL_MODEL_PATH, ID_COL,
                        LABEL_MAPPING, METADATA_PATH, MODEL_PATH, MODELS_DIR,
                        N_COMPACT_FEATURES, RANDOM_STATE, RAW_DIR, REPORTS_DIR,
                        TARGET_COL, TEST_SIZE)
from src.data_processing import build_feature_table, clean_application_rows
from src.features import HISTORY_PREFIXES, is_history_feature, select_feature_columns
from src.pipeline import build_pipeline

# Hyper-parameter search spaces (prefix "model__" = step name in the Pipeline)
SEARCH_SPACES = {
    "hist_gradient_boosting": {
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__min_samples_leaf": [50, 100, 200, 400],
        "model__l2_regularization": [0.0, 0.1, 1.0, 10.0],
        "model__max_features": [0.5, 0.8, 1.0],
        "model__class_weight": [None, "balanced"],
    },
    "logistic_regression": {"model__C": [0.01, 0.1, 1.0]},
    "random_forest": {
        "model__max_depth": [10, 14, 18],
        "model__min_samples_leaf": [20, 50, 100],
        "model__max_features": ["sqrt", 0.2],
    },
    "decision_tree": {
        "model__max_depth": [6, 8, 10, 12],
        "model__min_samples_leaf": [100, 200, 500],
    },
}
N_SEARCH_ITER = {"hist_gradient_boosting": 12, "random_forest": 6}  # others: full grid

# Finished experiments are checkpointed, so an interrupted run (sleep, crash)
# resumes where it stopped. Delete reports/checkpoints/ to recompute everything.
CHECKPOINT_DIR = REPORTS_DIR / "checkpoints"


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def _slug(label: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in label).strip("_")


def load_checkpoint(label: str):
    meta, oof = CHECKPOINT_DIR / f"{_slug(label)}.json", CHECKPOINT_DIR / f"{_slug(label)}.npy"
    if meta.exists():
        return json.loads(meta.read_text()), (np.load(oof) if oof.exists() else None)
    return None, None


def save_checkpoint(label: str, summary: dict, oof: np.ndarray | None = None) -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    (CHECKPOINT_DIR / f"{_slug(label)}.json").write_text(json.dumps(summary, indent=2, default=float))
    if oof is not None:
        np.save(CHECKPOINT_DIR / f"{_slug(label)}.npy", oof)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_training_data(sample: int | None = None):
    df = build_feature_table("train")
    df, row_report = clean_application_rows(df)
    if sample:
        df, _ = train_test_split(df, train_size=sample, stratify=df[TARGET_COL],
                                 random_state=RANDOM_STATE)
    y = df[TARGET_COL].astype(int)
    X = df.drop(columns=[TARGET_COL])
    return X, y, row_report


def held_out_split(X: pd.DataFrame, y: pd.Series):
    """The fixed stratified 80/20 split; every evaluation reuses this exact test set."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


# --------------------------------------------------------------------------- #
# Cross-validation helper
# --------------------------------------------------------------------------- #
def cross_validate_model(make_pipeline, X: pd.DataFrame, y: pd.Series, cv) -> tuple[dict, np.ndarray]:
    """Fit a fresh pipeline per fold; return summary metrics and out-of-fold probabilities.

    Out-of-fold (OOF) predictions let us choose a decision threshold without
    ever looking at the test set.
    """
    oof = np.zeros(len(y))
    fold_auc, fold_ap = [], []
    start = time.time()
    for train_idx, valid_idx in cv.split(X, y):
        pipe = make_pipeline()
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[valid_idx] = pipe.predict_proba(X.iloc[valid_idx])[:, 1]
        fold_auc.append(ev.roc_auc_score(y.iloc[valid_idx], oof[valid_idx]))
        fold_ap.append(ev.average_precision_score(y.iloc[valid_idx], oof[valid_idx]))
    threshold = ev.best_f1_threshold(y, oof)
    at_threshold = ev.classification_metrics(y, oof, threshold)
    summary = {
        "cv_roc_auc_mean": np.mean(fold_auc), "cv_roc_auc_std": np.std(fold_auc),
        "cv_pr_auc_mean": np.mean(fold_ap),
        "oof_threshold": threshold,
        **{f"oof_{k}": at_threshold[k] for k in ("accuracy", "precision", "recall", "f1")},
        "fit_minutes": (time.time() - start) / 60,
    }
    return summary, oof


# --------------------------------------------------------------------------- #
# Metadata for the API
# --------------------------------------------------------------------------- #
def load_column_descriptions() -> dict[str, str]:
    desc = pd.read_csv(RAW_DIR / "HomeCredit_columns_description.csv", encoding="latin-1")
    app = desc[desc["Table"].str.startswith("application")]
    return dict(zip(app["Row"].str.strip(), app["Description"]))


HISTORY_SOURCES = {"BUREAU_": "bureau.csv / bureau_balance.csv", "PREV_": "previous_application.csv",
                   "POS_": "POS_CASH_balance.csv", "INST_": "installments_payments.csv",
                   "CC_": "credit_card_balance.csv"}


def _clean_number(x) -> float:
    """Round away float32 noise (e.g. 449999.96875 -> 450000.0) for readable metadata."""
    x = float(x)
    return round(x) * 1.0 if abs(x) >= 1000 else round(x, 4)


def build_feature_metadata(X_train: pd.DataFrame, columns: list[str]) -> list[dict]:
    """Describe every API input: type, required/optional, allowed values, typical value."""
    descriptions = load_column_descriptions()
    features = []
    for col in columns:
        s = X_train[col]
        history = is_history_feature(col)
        info = {
            "name": col,
            "source": next((v for k, v in HISTORY_SOURCES.items() if col.startswith(k)),
                           "application_{train|test}.csv"),
            # Application fields that are (almost) never missing are required;
            # anything that can be missing - including all history - is optional.
            "required": (not history) and s.isna().mean() < 0.001,
            "missing_rate_train": round(float(s.isna().mean()), 4),
            "description": descriptions.get(col, f"Aggregated applicant history from {HISTORY_SOURCES.get(col.split('_')[0] + '_', 'history tables')}"),
        }
        if pd.api.types.is_numeric_dtype(s):
            info.update(type="numeric", min=_clean_number(s.min()), max=_clean_number(s.max()),
                        example=_clean_number(s.median()))
        else:
            cats = sorted(s.dropna().astype(str).unique().tolist())
            info.update(type="categorical", categories=cats, example=str(s.mode().iloc[0]))
        features.append(info)
    return features


# --------------------------------------------------------------------------- #
# Main training routine
# --------------------------------------------------------------------------- #
def main(quick: bool = False) -> None:
    for d in (MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # 1-2. Data and the untouched hold-out test split ------------------------
    X, y, row_report = load_training_data(sample=20_000 if quick else None)
    X_train, X_test, y_train, y_test = held_out_split(X, y)
    log(f"train={X_train.shape} test={X_test.shape} "
        f"positive rate train={y_train.mean():.4f} test={y_test.mean():.4f}")

    # 3. Column selection on training data only --------------------------------
    full_cols, dropped = select_feature_columns(X_train)
    app_cols = [c for c in full_cols if not is_history_feature(c)]
    log(f"features kept={len(full_cols)} (application={len(app_cols)}, "
        f"history={len(full_cols) - len(app_cols)}), dropped={len(dropped)}")

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    experiments: list[dict] = []

    def run_experiment(label, model_name, cols, scaler="quantile", **params):
        summary, oof = (None, None) if quick else load_checkpoint(label)
        if summary is None or oof is None:
            summary, oof = cross_validate_model(
                lambda: build_pipeline(model_name, scaler=scaler, **params), X_train[cols], y_train, cv)
            if not quick:
                save_checkpoint(label, summary, oof)
        else:
            log(f"(loaded checkpoint) {label}")
        experiments.append({"experiment": label, "model": model_name, "n_input_features": len(cols),
                            **summary})
        log(f"{label:<45} CV ROC-AUC={summary['cv_roc_auc_mean']:.4f} "
            f"± {summary['cv_roc_auc_std']:.4f}  PR-AUC={summary['cv_pr_auc_mean']:.4f}  "
            f"({summary['fit_minutes']:.1f} min)")
        return summary, oof

    # 4. Baseline comparison (default hyper-parameters) -----------------------
    baseline_scores = {}
    for name in ["logistic_regression", "decision_tree", "random_forest", "hist_gradient_boosting"]:
        summary, _ = run_experiment(f"baseline | {name} | all tables", name, full_cols)
        baseline_scores[name] = summary["cv_roc_auc_mean"]

    # Controlled experiments: one change at a time
    run_experiment("experiment | logistic_regression | StandardScaler", "logistic_regression",
                   full_cols, scaler="standard")
    run_experiment("experiment | hist_gradient_boosting | application table only",
                   "hist_gradient_boosting", app_cols)

    # 5. Tune the two best model families -------------------------------------
    top_two = sorted(baseline_scores, key=baseline_scores.get, reverse=True)[:2]
    log(f"tuning: {top_two}")
    tuned = {}
    for name in top_two:
        cached, _ = (None, None) if quick else load_checkpoint(f"tuned_{name}")
        if cached is not None:
            tuned[name] = (cached["best_score"], cached["best_params"])
            log(f"(loaded checkpoint) tuned {name}: CV ROC-AUC={cached['best_score']:.4f} "
                f"params={cached['best_params']}")
            continue
        space = SEARCH_SPACES[name]
        if name in N_SEARCH_ITER:
            search = RandomizedSearchCV(build_pipeline(name), space, scoring="roc_auc", cv=cv,
                                        n_iter=2 if quick else N_SEARCH_ITER[name],
                                        random_state=RANDOM_STATE, n_jobs=1, refit=False)
        else:
            search = GridSearchCV(build_pipeline(name), space, scoring="roc_auc", cv=cv,
                                  n_jobs=1, refit=False)
        start = time.time()
        search.fit(X_train[full_cols], y_train)
        results = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
        results[["params", "mean_test_score", "std_test_score", "mean_fit_time"]].to_csv(
            REPORTS_DIR / f"tuning_{name}.csv", index=False)
        params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        tuned[name] = (search.best_score_, params)
        if not quick:
            save_checkpoint(f"tuned_{name}", {"best_score": search.best_score_, "best_params": params})
        log(f"tuned {name}: CV ROC-AUC={search.best_score_:.4f} params={params} "
            f"({(time.time() - start) / 60:.1f} min)")

    best_name = max(tuned, key=lambda n: tuned[n][0])
    best_params = tuned[best_name][1]
    full_summary, full_oof = run_experiment(f"tuned | {best_name} | all tables",
                                            best_name, full_cols, **best_params)

    baseline_cols = list(full_cols)  # the LR baseline keeps the feature set it was compared on

    # Controlled experiment: the >60%-missing rule also removed history
    # aggregates whose missingness is structural (no credit card -> CC_* NaN).
    sparse_cols, sparse_dropped = select_feature_columns(
        X_train, missing_exempt_prefixes=HISTORY_PREFIXES)
    sparse_summary, sparse_oof = run_experiment(
        f"experiment | {best_name} | tuned + sparse history kept", best_name, sparse_cols, **best_params)
    # Decision on cross-validation only (never on the test set)
    if sparse_summary["cv_roc_auc_mean"] > full_summary["cv_roc_auc_mean"]:
        log(f"adopting the sparse-history feature set ({len(sparse_cols)} features)")
        full_cols, dropped, full_summary, full_oof = sparse_cols, sparse_dropped, sparse_summary, sparse_oof

    # 6. Compact feature set for the API ---------------------------------------
    # Permutation importance on a validation split from the TRAINING data.
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train[full_cols], y_train, test_size=0.2, stratify=y_train, random_state=RANDOM_STATE)
    start = time.time()
    cached, _ = (None, None) if quick else load_checkpoint(f"permutation_importance_{len(full_cols)}")
    if cached is not None:
        importance = pd.DataFrame(cached["importance"])
        log("(loaded checkpoint) permutation importance")
    else:
        selector = build_pipeline(best_name, **best_params).fit(X_fit, y_fit)
        X_val_s, _, y_val_s, _ = train_test_split(
            X_val, y_val, train_size=min(20_000, len(X_val) - 2), stratify=y_val,
            random_state=RANDOM_STATE)
        perm = permutation_importance(selector, X_val_s, y_val_s, scoring="roc_auc",
                                      n_repeats=3, random_state=RANDOM_STATE, n_jobs=1)
        importance = (pd.DataFrame({"feature": full_cols, "importance_mean": perm.importances_mean,
                                    "importance_std": perm.importances_std})
                      .sort_values("importance_mean", ascending=False).reset_index(drop=True))
        if not quick:
            save_checkpoint(f"permutation_importance_{len(full_cols)}",
                            {"importance": importance.to_dict("list")})
    importance.to_csv(REPORTS_DIR / "permutation_importance.csv", index=False)
    ev.plot_importance(importance, FIGURES_DIR / "permutation_importance.png")
    compact_cols = importance["feature"].head(N_COMPACT_FEATURES).tolist()
    log(f"permutation importance done ({(time.time() - start) / 60:.1f} min); "
        f"compact features: {compact_cols}")

    compact_summary, compact_oof = run_experiment(
        f"compact | {best_name} | top {len(compact_cols)} of {len(full_cols)} raw inputs",
        best_name, compact_cols, **best_params)

    pd.DataFrame(experiments).to_csv(REPORTS_DIR / "experiments.csv", index=False)

    # Threshold choice (out-of-fold only): F1-optimal, plus a cost-based alternative
    served_threshold = compact_summary["oof_threshold"]
    costs = ev.cost_curve(y_train, compact_oof)
    cost_threshold = float(costs.loc[costs["cost_per_applicant"].idxmin(), "threshold"])
    costs.to_csv(REPORTS_DIR / "cost_curve_oof.csv", index=False)
    ev.plot_cost_curve(costs, {"F1-optimal threshold": served_threshold,
                               "cost-optimal threshold": cost_threshold},
                       FIGURES_DIR / "cost_curve.png")

    # 7. Refit on the full training set and evaluate ONCE on the test set -----
    log("refitting final models on the full training set")
    full_model = build_pipeline(best_name, **best_params).fit(X_train[full_cols], y_train)
    compact_model = build_pipeline(best_name, **best_params).fit(X_train[compact_cols], y_train)
    baseline_model = build_pipeline("logistic_regression").fit(X_train[baseline_cols], y_train)

    p_full = full_model.predict_proba(X_test[full_cols])[:, 1]
    p_compact = compact_model.predict_proba(X_test[compact_cols])[:, 1]
    p_base = baseline_model.predict_proba(X_test[baseline_cols])[:, 1]
    base_threshold = next(e["oof_threshold"] for e in experiments
                          if e["experiment"] == "baseline | logistic_regression | all tables")

    test_metrics = {
        "baseline_logistic_regression": ev.classification_metrics(y_test, p_base, base_threshold),
        f"full_{best_name}": ev.classification_metrics(y_test, p_full, full_summary["oof_threshold"]),
        f"compact_{best_name}": ev.classification_metrics(y_test, p_compact, served_threshold),
        f"compact_{best_name}_cost_threshold": ev.classification_metrics(y_test, p_compact, cost_threshold),
    }
    for k, m in test_metrics.items():
        log(f"TEST {k:<50} ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f} "
            f"P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} Acc={m['accuracy']:.3f}")

    probas = {"Logistic Regression baseline": p_base, f"Full {best_name}": p_full,
              f"Compact {best_name} (API)": p_compact}
    ev.plot_roc_pr(y_test, probas, FIGURES_DIR / "roc_pr_curves.png")
    ev.plot_calibration(y_test, probas, FIGURES_DIR / "calibration.png")
    ev.plot_confusion(y_test, p_compact, served_threshold, "Compact model (API), test set",
                      FIGURES_DIR / "confusion_matrix_compact.png")
    ev.plot_confusion(y_test, p_full, full_summary["oof_threshold"], "Full model, test set",
                      FIGURES_DIR / "confusion_matrix_full.png")

    # Fairness slices on the test set (CODE_GENDER is NOT a model input)
    age = pd.cut(-X_test["DAYS_BIRTH"] / 365.25, [0, 30, 40, 50, 60, 120],
                 labels=["<30", "30-39", "40-49", "50-59", "60+"])
    fairness = {"gender": ev.fairness_table(y_test, p_compact, served_threshold, X_test["CODE_GENDER"]),
                "age_band": ev.fairness_table(y_test, p_compact, served_threshold, age)}
    for key, table in fairness.items():
        table.to_csv(REPORTS_DIR / f"fairness_{key}.csv", index=False)

    pd.DataFrame({ID_COL: X_test[ID_COL].values, "y_true": y_test.values,
                  "proba_baseline": p_base, "proba_full": p_full, "proba_compact": p_compact,
                  "CODE_GENDER": X_test["CODE_GENDER"].values, "age_band": age.astype(str).values}
                 ).to_parquet(REPORTS_DIR / "test_predictions.parquet")

    # 8. Save artifacts ---------------------------------------------------------
    joblib.dump(compact_model, MODEL_PATH, compress=3)
    joblib.dump(full_model, FULL_MODEL_PATH, compress=3)

    metadata = {
        "model_name": f"compact_{best_name}",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quick_mode": quick,
        "sklearn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "random_state": RANDOM_STATE,
        "target": {"column": TARGET_COL, "label_mapping": LABEL_MAPPING,
                   "positive_class_meaning": "payment difficulties (late payment on early instalments)"},
        "threshold": served_threshold,
        "threshold_selection": "maximises F1 on out-of-fold training predictions",
        "cost_optimal_threshold": cost_threshold,
        "risk_bands": {"low": [0.0, served_threshold / 2],
                       "medium": [served_threshold / 2, served_threshold],
                       "high": [served_threshold, 1.0]},
        "best_params": best_params,
        "features": build_feature_metadata(X_train, compact_cols),
        "full_model_feature_count": len(full_cols),
        "train_rows": len(X_train), "test_rows": len(X_test),
        "train_positive_rate": float(y_train.mean()),
        "cv": {"compact": compact_summary, "full": full_summary},
        "test_metrics": test_metrics,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, default=float))
    (REPORTS_DIR / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2, default=float))
    (REPORTS_DIR / "data_cleaning.json").write_text(json.dumps(
        {"rows": row_report, "dropped_columns": dropped, "kept_columns": full_cols}, indent=2))
    log(f"saved {MODEL_PATH.name}, {FULL_MODEL_PATH.name}, {METADATA_PATH.name}  "
        f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="20k-row sample for a smoke test")
    main(quick=parser.parse_args().quick)
