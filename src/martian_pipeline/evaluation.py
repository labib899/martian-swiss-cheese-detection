from __future__ import annotations

from typing import Any

import numpy as np


def compute_metrics(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    pred = (pred_mask > 0).astype(np.uint8)
    gt = (gt_mask > 0).astype(np.uint8)

    tp = int(np.logical_and(pred == 1, gt == 1).sum())
    fp = int(np.logical_and(pred == 1, gt == 0).sum())
    fn = int(np.logical_and(pred == 0, gt == 1).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    quality = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0

    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "quality": quality,
    }


def summarize_metrics(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    metric_names = ["precision", "recall", "f1_score", "quality"]
    if not rows:
        return []

    summary: list[dict[str, str]] = []
    for metric in metric_names:
        vals = np.array([float(r[metric]) for r in rows], dtype=np.float64)
        summary.append(
            {
                "metric": metric,
                "mean": f"{vals.mean():.6f}",
                "std": f"{vals.std(ddof=0):.6f}",
            }
        )
    return summary
