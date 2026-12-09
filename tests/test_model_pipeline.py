"""Smoke tests for the torch / raster parts, using a tiny fake Airbus folder."""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("segmentation_models_pytorch")
rasterio = pytest.importorskip("rasterio")

import cv2  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

from dvd.data.airbus import AirbusShips, build_index, split_index  # noqa: E402
from dvd.data.rle import rle_encode  # noqa: E402
from dvd.inference.sentinel2 import extract_detections, predict_scene, water_mask  # noqa: E402
from dvd.models.unet import BCEDiceLoss, build_model  # noqa: E402
from dvd.storage.cog import codec_sizes, write_cog  # noqa: E402

CFG = {
    "model": {"encoder": "resnet18", "encoder_weights": None, "input_size": 128},
    "gsd": {"enabled": True, "source_m": 1.5, "target_m": 10.0, "min_ship_length_m": 40},
}


@pytest.fixture
def airbus_dir(tmp_path):
    (tmp_path / "train_v2").mkdir()
    rows = []
    for i in range(6):
        img = np.full((768, 768, 3), 40, np.uint8)
        mask = np.zeros((768, 768), np.uint8)
        if i % 2 == 0:
            mask[300:330, 200:400] = 1
            img[mask > 0] = 220
        name = f"img{i}.jpg"
        cv2.imwrite(str(tmp_path / "train_v2" / name), img)
        rows.append((name, rle_encode(mask) or np.nan))
    pd.DataFrame(rows, columns=["ImageId", "EncodedPixels"]).to_csv(
        tmp_path / "train_ship_segmentations_v2.csv", index=False)
    return tmp_path


def test_index_split_dataset(airbus_dir):
    idx = build_index(airbus_dir)
    assert (airbus_dir / "index.parquet").exists() and len(idx) == 6
    tr, va = split_index(idx, empty_fraction=1.0, val_fraction=0.3, seed=0)
    assert len(tr) + len(va) == 6
    ds = AirbusShips(idx, airbus_dir / "train_v2", 128, CFG["gsd"], augment=True)
    x, y = ds[0]
    assert x.shape == (3, 128, 128) and y.shape == (1, 128, 128) and y.sum() > 0


def test_model_forward_and_loss():
    m = build_model(CFG, pretrained=False)
    x = torch.randn(2, 3, 128, 128)
    out = m(x)
    assert out.shape == (2, 1, 128, 128)
    loss = BCEDiceLoss()(out, torch.zeros_like(out))
    loss.backward()
    assert torch.isfinite(loss)


def test_predict_scene_and_detections():
    m = build_model(CFG, pretrained=False).eval()
    rgb = np.random.default_rng(0).integers(0, 255, (100, 150, 3), dtype=np.uint8)
    prob = predict_scene(m, rgb, CFG)
    assert prob.shape == (100, 150) and 0 <= prob.min() and prob.max() <= 1
    fake = np.zeros((100, 150), np.float32)
    fake[40:44, 50:75] = 0.9                         # a 250 m x 40 m "ship"
    tr = from_origin(320000, 3260000, 10, 10)
    d = extract_detections(fake, np.ones_like(fake, bool), tr, "EPSG:32615", 0.5, 3)
    assert len(d) == 1 and 200 < d.length_m[0] < 300 and 29 < d.lat[0] < 30


def test_water_mask_keeps_ship_inside_water():
    g = np.full((80, 80), 0.08, np.float32)
    nir = np.full((80, 80), 0.01, np.float32)        # water
    nir[:, :15] = 0.3                                 # land strip
    nir[40:43, 40:60] = 0.3                           # ship: bright NIR inside water
    wm = water_mask(g, nir, np.full((80, 80), 6), 0.0)
    assert wm[41, 50] and not wm[41, 5]


def test_cog_codecs(tmp_path):
    arr = np.zeros((512, 512), np.uint8)
    arr[100:120, 100:300] = 230
    tr = from_origin(320000, 3260000, 10, 10)
    write_cog(tmp_path / "p.tif", arr, tr, "EPSG:32615")
    s = codec_sizes(arr, tr, "EPSG:32615")
    assert s["ZSTD"] < s["NONE"] / 10
