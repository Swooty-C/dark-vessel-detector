"""Ground-sample-distance (GSD) simulation.

The model is trained on Airbus SPOT imagery (~1.5 m/px) but run on Sentinel-2 (10 m/px).
Strategy: keep ONE pixel grid (1.5 m/px) everywhere and vary only the information content.

  * Training: degrade Airbus to 10 m (area-downsample, then bilinear-upsample back),
    and remove labels for ships too short to be visible at 10 m.
  * Inference: upsample Sentinel-2 by 10 / 1.5 so a ship has the same pixel size it
    had during training.
"""
from __future__ import annotations

import cv2
import numpy as np
from skimage.measure import label, regionprops


def degrade_to_gsd(img: np.ndarray, source_m: float, target_m: float) -> np.ndarray:
    """Simulate a coarser sensor while keeping the input shape."""
    if target_m <= source_m:
        return img
    h, w = img.shape[:2]
    scale = source_m / target_m
    small = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def upsample_factor(sensor_m: float, model_m: float) -> float:
    """How much to enlarge sensor imagery so it matches the model's pixel grid."""
    return sensor_m / model_m


def drop_small_ships(mask: np.ndarray, px_m: float, min_length_m: float) -> np.ndarray:
    """Remove connected components whose major-axis length is below `min_length_m`."""
    if min_length_m <= 0 or mask.max() == 0:
        return mask
    lab = label(mask > 0, connectivity=2)
    keep = np.zeros_like(mask, dtype=np.uint8)
    for r in regionprops(lab):
        if r.axis_major_length * px_m >= min_length_m:
            keep[lab == r.label] = 1
    return keep
