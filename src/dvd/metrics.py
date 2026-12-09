"""Pixel- and object-level metrics.

`object_f2` follows the Airbus competition metric: per image, match predicted ship
instances to true instances at IoU thresholds 0.50:0.95, compute F2 at each, and average.
F2 weights recall over precision, which fits dark-vessel search: a missed ship costs
more than a false alarm an analyst can dismiss.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.measure import label

THRESHOLDS = np.arange(0.5, 1.0, 0.05)


def pixel_iou(pred: np.ndarray, true: np.ndarray) -> float:
    p, t = pred > 0, true > 0
    union = np.logical_or(p, t).sum()
    return 1.0 if union == 0 else float(np.logical_and(p, t).sum() / union)


def instances(mask: np.ndarray) -> list[np.ndarray]:
    lab = label(mask > 0, connectivity=2)
    return [lab == i for i in range(1, lab.max() + 1)]


def _iou_matrix(preds: list[np.ndarray], trues: list[np.ndarray]) -> np.ndarray:
    m = np.zeros((len(preds), len(trues)))
    for i, p in enumerate(preds):
        for j, t in enumerate(trues):
            u = np.logical_or(p, t).sum()
            m[i, j] = np.logical_and(p, t).sum() / u if u else 0.0
    return m


def object_f2(pred: np.ndarray, true: np.ndarray, beta: float = 2.0) -> float:
    P, T = instances(pred), instances(true)
    if not P and not T:
        return 1.0
    if not P or not T:
        return 0.0
    iou = _iou_matrix(P, T)
    r, c = linear_sum_assignment(-iou)
    matched = iou[r, c]
    b2 = beta**2
    scores = []
    for th in THRESHOLDS:
        tp = int((matched > th).sum())
        fp, fn = len(P) - tp, len(T) - tp
        scores.append((1 + b2) * tp / ((1 + b2) * tp + b2 * fn + fp))
    return float(np.mean(scores))
