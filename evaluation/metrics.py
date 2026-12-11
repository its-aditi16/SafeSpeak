"""Metric computation shared by training scripts and the evaluation module.

All numbers shown in the app come from these functions applied to real
model predictions on held-out data.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)


def compute_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    y_score: np.ndarray | None = None,
    positive_label: str | None = None,
) -> dict:
    """Return a JSON-serialisable dict with all metrics required by the project brief."""
    labels = list(labels)
    p_ma, r_ma, f_ma, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    p_w, r_w, f_w, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
    p_c, r_c, f_c, s_c = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    out = {
        "n_samples": int(len(y_true)),
        "labels": labels,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(p_ma),
        "recall_macro": float(r_ma),
        "f1_macro": float(f_ma),
        "precision_weighted": float(p_w),
        "recall_weighted": float(r_w),
        "f1_weighted": float(f_w),
        "per_class": {
            lab: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
            for lab, p, r, f, s in zip(labels, p_c, r_c, f_c, s_c)
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, labels=labels, digits=4, zero_division=0
        ),
    }
    if y_score is not None and positive_label is not None and len(set(y_true)) == 2:
        y_bin = np.array([1 if y == positive_label else 0 for y in y_true])
        try:
            out["roc_auc"] = float(roc_auc_score(y_bin, y_score))
        except ValueError:
            pass
    return out
