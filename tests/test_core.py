import numpy as np
import pandas as pd
import pytest

from dvd.compression.benchmark import encode_decode, mask_storage, psnr
from dvd.data.gsd import degrade_to_gsd, drop_small_ships
from dvd.data.rle import masks_union, rle_decode, rle_encode
from dvd.metrics import object_f2, pixel_iou


def rect_mask(shape=(768, 768), boxes=()):
    m = np.zeros(shape, np.uint8)
    for y0, x0, y1, x1 in boxes:
        m[y0:y1, x0:x1] = 1
    return m


# ---------- RLE
def test_rle_roundtrip_random():
    rng = np.random.default_rng(0)
    for _ in range(5):
        m = (rng.random((64, 48)) > 0.7).astype(np.uint8)
        assert np.array_equal(rle_decode(rle_encode(m), m.shape), m)


def test_rle_is_column_major_one_indexed():
    m = rle_decode("1 3", (4, 4))  # first 3 pixels go DOWN column 0
    assert m[:3, 0].tolist() == [1, 1, 1] and m.sum() == 3


def test_rle_empty_and_nan():
    assert rle_decode(float("nan"), (8, 8)).sum() == 0
    assert rle_encode(np.zeros((8, 8), np.uint8)) == ""


def test_masks_union():
    a = rle_encode(rect_mask((32, 32), [(0, 0, 4, 4)]))
    b = rle_encode(rect_mask((32, 32), [(10, 10, 12, 20)]))
    assert masks_union([a, b], (32, 32)).sum() == 16 + 20


# ---------- GSD
def test_degrade_keeps_shape_and_blurs():
    img = np.zeros((768, 768, 3), np.uint8)
    img[::2] = 255
    out = degrade_to_gsd(img, 1.5, 10)
    assert out.shape == img.shape and out.std() < img.std() / 4


def test_drop_small_ships():
    m = rect_mask(boxes=[(100, 100, 106, 110),     # 10 px * 1.5 m = 15 m  -> dropped
                         (300, 300, 320, 420)])    # 120 px * 1.5 m = 180 m -> kept
    out = drop_small_ships(m, 1.5, 40)
    assert out[300:320, 300:420].all() and out[100:106, 100:110].sum() == 0


# ---------- metrics
def test_metrics():
    t = rect_mask((64, 64), [(5, 5, 15, 25), (40, 40, 50, 50)])
    assert pixel_iou(t, t) == 1.0 and object_f2(t, t) == 1.0
    empty = np.zeros_like(t)
    assert object_f2(empty, empty) == 1.0 and object_f2(empty, t) == 0.0
    one = rect_mask((64, 64), [(5, 5, 15, 25)])
    assert 0 < object_f2(one, t) < 1  # 1 TP, 1 FN -> F2 = 5/9
    assert object_f2(one, t) == pytest.approx(5 / 9)


# ---------- compression
def test_jpeg_smaller_at_lower_quality():
    rng = np.random.default_rng(1)
    img = (rng.random((128, 128, 3)) * 255).astype(np.uint8)
    hi, nhi = encode_decode(img, "JPEG", 95)
    lo, nlo = encode_decode(img, "JPEG", 10)
    assert nlo < nhi and psnr(img, hi) > psnr(img, lo)
    png, _ = encode_decode(img, "PNG", None)
    assert np.array_equal(png, img)


def test_mask_storage_rle_beats_raw():
    s = mask_storage(rect_mask(boxes=[(10, 10, 40, 200)]))
    assert s["rle_text"] < s["bitpacked"] < s["raw_uint8"]
