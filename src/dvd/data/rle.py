"""Run-length encoding in the Airbus / Kaggle format.

Pixels are numbered top-to-bottom, then left-to-right (column-major), 1-indexed.
"""
from __future__ import annotations

import numpy as np


def rle_decode(rle: str | float | None, shape: tuple[int, int] = (768, 768)) -> np.ndarray:
    """Decode an RLE string to a uint8 mask of `shape` (H, W). NaN/empty -> all zeros."""
    h, w = shape
    mask = np.zeros(h * w, dtype=np.uint8)
    if rle is None or (isinstance(rle, float) and np.isnan(rle)) or rle == "":
        return mask.reshape(w, h).T
    s = np.asarray(rle.split(), dtype=np.int64)
    starts, lengths = s[0::2] - 1, s[1::2]
    for st, ln in zip(starts, lengths):
        mask[st : st + ln] = 1
    return mask.reshape(w, h).T  # column-major -> (H, W)


def rle_encode(mask: np.ndarray) -> str:
    """Encode a binary (H, W) mask to an RLE string. Empty mask -> ''."""
    pixels = np.concatenate([[0], mask.T.flatten().astype(np.uint8), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[0::2]
    return " ".join(map(str, runs))


def masks_union(rles: list, shape: tuple[int, int] = (768, 768)) -> np.ndarray:
    """Combine one image's per-ship RLE rows into a single binary mask."""
    m = np.zeros(shape, dtype=np.uint8)
    for r in rles:
        m |= rle_decode(r, shape)
    return m
