"""Metrics, threshold selection, cost analysis, fairness slices and plots."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # render to files; no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)

# Illustrative business costs (NOT real Home Credit figures):
# a missed defaulter (false negative) costs ~5x a wrongly rejected good client
# (false positive = lost interest income / unhappy customer).
COST_FALSE_NEGATIVE = 5.0
COST_FALSE_POSITIVE = 1.0


def classification_metrics(y_true, proba, threshold: float) -> dict:
    """Threshold-free (ROC-AUC, PR-AUC) and threshold-based metrics."""
    y_true = np.asarray(y_true)
    y_pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def best_f1_threshold(y_true, proba) -> float:
    """Threshold that maximises F1 (meant for out-of-fold predictions only)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    return float(thresholds[np.argmax(f1[:-1])])


def cost_curve(y_true, proba, thresholds=None) -> pd.DataFrame:
    """Average cost per applicant for a range of thresholds."""
    y_true = np.asarray(y_true)
    thresholds = np.linspace(0.02, 0.9, 89) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        pred = proba >= t
        fn = np.sum(~pred & (y_true == 1))
        fp = np.sum(pred & (y_true == 0))
        rows.append({"threshold": t, "fn": fn, "fp": fp,
                     "cost_per_applicant": (COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp) / len(y_true)})
    return pd.DataFrame(rows)


def fairness_table(y_true, proba, threshold: float, groups: pd.Series) -> pd.DataFrame:
    """Per-group ROC-AUC, flagged rate, true-positive and false-positive rates."""
    df = pd.DataFrame({"y": np.asarray(y_true), "p": proba, "g": np.asarray(groups)})
    rows = []
    for g, part in df.groupby("g", observed=True):
        pred = part["p"] >= threshold
        pos, neg = part["y"] == 1, part["y"] == 0
        rows.append({
            "group": g, "n": len(part),
            "actual_default_rate": part["y"].mean(),
            "mean_predicted_probability": part["p"].mean(),
            "flagged_rate": pred.mean(),
            "tpr_recall": (pred & pos).sum() / max(pos.sum(), 1),
            "fpr": (pred & neg).sum() / max(neg.sum(), 1),
            "roc_auc": roc_auc_score(part["y"], part["p"]) if part["y"].nunique() == 2 else np.nan,
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Plots (all saved as PNG)
# --------------------------------------------------------------------------- #
def plot_roc_pr(y_true, probas: dict[str, np.ndarray], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_true, p):.3f})")
        prec, rec, _ = precision_recall_curve(y_true, p)
        axes[1].plot(rec, prec, label=f"{name} (AP={average_precision_score(y_true, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set(title="ROC curve (test set)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].axhline(np.mean(y_true), color="k", ls="--", lw=1, label="no-skill baseline")
    axes[1].set(title="Precision-Recall curve (test set)", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_calibration(y_true, probas: dict[str, np.ndarray], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, p in probas.items():
        frac_pos, mean_pred = calibration_curve(y_true, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "o-", label=name)
    lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([0, lim], [0, lim], "k--", lw=1, label="perfect calibration")
    ax.set(title="Calibration (test set)", xlabel="Mean predicted probability",
           ylabel="Observed default rate")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_confusion(y_true, proba, threshold: float, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, (proba >= threshold).astype(int), ax=ax, colorbar=False,
        display_labels=["no difficulties (0)", "difficulties (1)"], values_format=",")
    ax.set_title(f"{title}\nthreshold = {threshold:.3f}")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_cost_curve(costs: pd.DataFrame, chosen: dict[str, float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(costs["threshold"], costs["cost_per_applicant"])
    for label, t in chosen.items():
        ax.axvline(t, ls="--", lw=1, label=f"{label} = {t:.3f}", color="C1" if "F1" in label else "C2")
    ax.set(title=f"Illustrative cost per applicant (FN cost={COST_FALSE_NEGATIVE:g}, "
                 f"FP cost={COST_FALSE_POSITIVE:g}), out-of-fold",
           xlabel="Decision threshold", ylabel="Average cost")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_importance(importance: pd.DataFrame, path: Path, top: int = 25) -> None:
    data = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(data) + 1.5))
    ax.barh(data["feature"], data["importance_mean"], xerr=data["importance_std"], color="C0")
    ax.set(title="Permutation importance (drop in validation ROC-AUC)", xlabel="Mean AUC decrease")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
