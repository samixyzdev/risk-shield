"""Evaluation metrics for fraud model."""

import json
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Compute standard classification metrics."""
    y_pred = (y_prob >= threshold).astype(int)
    pr_auc = average_precision_score(y_true, y_prob)
    roc_auc = roc_auc_score(y_true, y_prob)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    # FPR
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "pr_auc": float(pr_auc),
        "roc_auc": float(roc_auc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "threshold": float(threshold),
        "n_samples": int(len(y_true)),
        "n_positive": int(y_true.sum()),
    }


def compute_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    t_review: float,
    t_deny: float,
    cost_fn: float = 100.0,
    cost_fp: float = 5.0,
    cost_review: float = 2.0,
) -> float:
    """Compute total cost under 3-way decision policy."""
    total_cost = 0.0
    for yt, yp in zip(y_true, y_prob):
        if yp >= t_deny:
            # DENY: cost if false positive
            if yt == 0:
                total_cost += cost_fp
        elif yp >= t_review:
            # REVIEW: always costs review_cost
            total_cost += cost_review
        else:
            # APPROVE: cost if false negative
            if yt == 1:
                total_cost += cost_fn
    return total_cost


def find_fpr_at_recall(y_true: np.ndarray, y_prob: np.ndarray, target_recall: float = 0.90) -> dict:
    """Find the threshold and FPR that achieves at least target_recall."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns descending recall
    for i in range(len(recalls)):
        if recalls[i] >= target_recall:
            idx = i
    # Walk to find best precision at target recall
    best_idx = None
    for i in range(len(recalls)):
        if recalls[i] >= target_recall:
            if best_idx is None or precisions[i] > precisions[best_idx]:
                best_idx = i
    if best_idx is not None and best_idx < len(thresholds):
        thresh = thresholds[best_idx]
        y_pred = (y_prob >= thresh).astype(int)
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        tn = ((y_pred == 0) & (y_true == 0)).sum()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        return {
            "threshold": float(thresh),
            "recall": float(recalls[best_idx]),
            "precision": float(precisions[best_idx]),
            "fpr": float(fpr),
        }
    return {"threshold": 0.5, "recall": 0.0, "precision": 0.0, "fpr": 0.0}


def optimize_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    cost_fn: float = 100.0,
    cost_fp: float = 5.0,
    cost_review: float = 2.0,
) -> dict:
    """Grid search for optimal t_review and t_deny to minimize cost."""
    best_cost = float("inf")
    best_t = {"t_review": 0.3, "t_deny": 0.7}

    for t_review in np.arange(0.10, 0.60, 0.05):
        for t_deny in np.arange(t_review + 0.10, 0.95, 0.05):
            cost = compute_cost(y_true, y_prob, t_review, t_deny, cost_fn, cost_fp, cost_review)
            if cost < best_cost:
                best_cost = cost
                best_t = {"t_review": round(float(t_review), 2), "t_deny": round(float(t_deny), 2)}

    best_t["cost"] = float(best_cost)
    return best_t
