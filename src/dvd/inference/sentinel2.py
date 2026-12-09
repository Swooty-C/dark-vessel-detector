"""Run the ship model on Sentinel-2 L2A scenes from Microsoft Planetary Computer.

Pipeline per scene:
  1. STAC search (bbox, dates, cloud cover) -> signed asset URLs.
  2. Windowed read of only the AOI from B02/B03/B04/B08 (10 m) + SCL (20 m) -- we never
     download the full ~800 MB tile.
  3. Water mask from NDWI, with holes filled so ships (bright in NIR) stay inside water.
     Clouds / shadows removed with the SCL scene classification band.
  4. Tile the AOI, upsample each tile to the model's pixel grid, predict, stitch.
  5. Connected components -> detections (lon, lat, length, width, score).

    python -m dvd.inference.sentinel2 --config configs/default.yaml
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform as warp_transform
from rasterio.warp import transform_bounds
from rasterio.windows import Window, from_bounds
from skimage.measure import label, regionprops
from scipy.ndimage import binary_dilation
from skimage.morphology import disk, remove_small_holes

S2_GSD_M = 10.0
SCL_INVALID = {0, 1, 3, 8, 9, 10}  # no-data, saturated, cloud shadow, cloud med/high, cirrus


# ---------------------------------------------------------------- STAC
def search_scenes(cfg: dict):
    import planetary_computer
    import pystac_client

    inf = cfg["inference"]
    cat = pystac_client.Client.open(inf["stac_url"], modifier=planetary_computer.sign_inplace)
    search = cat.search(
        collections=[inf["collection"]], bbox=inf["bbox"], datetime=inf["date_range"],
        query={"eo:cloud_cover": {"lt": inf["max_cloud_cover"]}},
    )
    return sorted(search.items(), key=lambda it: it.datetime)


def _boa_offset(item) -> float:
    """L2A processing baseline >= 04.00 (Jan 2022+) adds a -1000 DN offset."""
    pb = str(item.properties.get("s2:processing_baseline", "00.00"))
    return -1000.0 if pb >= "04.00" else 0.0


def read_aoi(item, bbox) -> dict:
    """Read the AOI window of the bands we need. Returns reflectance arrays + georeferencing."""
    out = {}
    with rasterio.open(item.assets["B04"].href) as ref:
        crs = ref.crs
        bounds = transform_bounds("EPSG:4326", crs, *bbox)
        win = from_bounds(*bounds, transform=ref.transform).round_offsets().round_lengths()
        win = win.intersection(Window(0, 0, ref.width, ref.height))
        transform = ref.window_transform(win)
        shape = (int(win.height), int(win.width))
    offset = _boa_offset(item)
    for b in ("B02", "B03", "B04", "B08"):
        with rasterio.open(item.assets[b].href) as src:
            dn = src.read(1, window=win).astype(np.float32)
        out[b] = np.clip((dn + offset) / 10000.0, 0, 1)
    with rasterio.open(item.assets["SCL"].href) as src:  # 20 m -> resample to 10 m grid
        w20 = from_bounds(*rasterio.transform.array_bounds(*shape, transform), transform=src.transform)
        out["SCL"] = src.read(1, window=w20, out_shape=shape, resampling=rasterio.enums.Resampling.nearest)
    out.update(transform=transform, crs=crs, shape=shape)
    return out


# ---------------------------------------------------------------- masks / colour
def water_mask(green: np.ndarray, nir: np.ndarray, scl: np.ndarray, thr: float = 0.0,
               ship_hole_px: int = 600) -> np.ndarray:
    ndwi = (green - nir) / (green + nir + 1e-6)
    water = ndwi > thr
    # Ships are bright in NIR so they punch holes in the water mask -> fill small holes.
    try:  # scikit-image >= 0.26
        water = remove_small_holes(water, max_size=ship_hole_px)
    except TypeError:
        water = remove_small_holes(water, area_threshold=ship_hole_px)
    valid = ~np.isin(scl, list(SCL_INVALID))
    # Erode the coastline slightly: piers / shoreline clutter cause most false positives.
    land = binary_dilation(~water, structure=disk(2))
    return water & ~land & valid


def to_true_color(r, g, b, max_reflectance: float = 0.25, gamma: float = 1.2) -> np.ndarray:
    """Reflectance -> uint8 RGB that roughly matches the look of Airbus JPEG tiles."""
    rgb = np.stack([r, g, b], -1) / max_reflectance
    rgb = np.clip(rgb, 0, 1) ** (1 / gamma)
    return (rgb * 255).astype(np.uint8)


# ---------------------------------------------------------------- model
def model_pixel_m(cfg: dict, airbus_tile_px: int = 768) -> float:
    """Physical size of one model input pixel (Airbus 768 px tiles resized to input_size)."""
    return cfg["gsd"]["source_m"] * airbus_tile_px / cfg["model"]["input_size"]


def predict_scene(model, rgb: np.ndarray, cfg: dict, device: str = "cpu", batch: int = 16) -> np.ndarray:
    import torch

    from ..data.airbus import AirbusShips

    size = cfg["model"]["input_size"]
    factor = S2_GSD_M / model_pixel_m(cfg)            # e.g. 10 / 3.0 = 3.33x upsample
    tile = int(round(size / factor))                    # S2 pixels per model tile
    stride = max(1, int(tile * 0.75))                   # 25% overlap
    H, W = rgb.shape[:2]
    acc = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.float32)
    ys = list(range(0, max(H - tile, 0) + 1, stride)) or [0]
    xs = list(range(0, max(W - tile, 0) + 1, stride)) or [0]
    if ys[-1] + tile < H:
        ys.append(H - tile)
    if xs[-1] + tile < W:
        xs.append(W - tile)
    coords = [(y, x) for y in ys for x in xs]

    model.eval()
    for i in range(0, len(coords), batch):
        chunk = coords[i : i + batch]
        tiles = []
        for y, x in chunk:
            t = rgb[y : y + tile, x : x + tile]
            t = cv2.copyMakeBorder(t, 0, tile - t.shape[0], 0, tile - t.shape[1], cv2.BORDER_REFLECT)
            tiles.append(AirbusShips.to_tensor(cv2.resize(t, (size, size), interpolation=cv2.INTER_CUBIC)))
        with torch.no_grad():
            p = torch.sigmoid(model(torch.stack(tiles).to(device))).cpu().numpy()[:, 0]
        for (y, x), pi in zip(chunk, p):
            pi = cv2.resize(pi, (tile, tile), interpolation=cv2.INTER_AREA)
            h, w = min(tile, H - y), min(tile, W - x)
            acc[y : y + h, x : x + w] += pi[:h, :w]
            cnt[y : y + h, x : x + w] += 1
    return acc / np.maximum(cnt, 1)


def extract_detections(prob: np.ndarray, valid: np.ndarray, transform, crs, thr: float,
                       min_px: int) -> pd.DataFrame:
    lab = label((prob > thr) & valid, connectivity=2)
    rows = []
    for r in regionprops(lab, intensity_image=prob):
        if r.area < min_px:
            continue
        cy, cx = r.centroid
        x, y = rasterio.transform.xy(transform, cy, cx)
        rows.append(dict(x=x, y=y, length_m=max(r.axis_major_length, 1) * S2_GSD_M,
                         width_m=max(r.axis_minor_length, 1) * S2_GSD_M, area_m2=r.area * S2_GSD_M**2,
                         score=float(r.intensity_mean), orientation_deg=float(np.degrees(r.orientation))))
    df = pd.DataFrame(rows, columns=["x", "y", "length_m", "width_m", "area_m2", "score", "orientation_deg"])
    if len(df):
        lon, lat = warp_transform(crs, "EPSG:4326", df.x.tolist(), df.y.tolist())
        df["lon"], df["lat"] = lon, lat
    else:
        df["lon"], df["lat"] = [], []
    return df.drop(columns=["x", "y"])


# ---------------------------------------------------------------- main
def main() -> None:
    import torch

    from ..config import cli_config
    from ..models.unet import load_checkpoint
    from ..storage.cog import write_cog

    cfg, args = cli_config("Sentinel-2 ship inference")
    inf = cfg["inference"]
    out = Path(inf["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_checkpoint(cfg, args.checkpoint or str(Path(cfg["train"]["out_dir"]) / "best.pt"), device)

    items = search_scenes(cfg)
    print(f"{len(items)} scenes")
    scenes, dets = [], []
    for it in items:
        a = read_aoi(it, inf["bbox"])
        rgb = to_true_color(a["B04"], a["B03"], a["B02"])
        valid = water_mask(a["B03"], a["B08"], a["SCL"], inf["ndwi_water_threshold"])
        if valid.mean() < 0.02:
            print(f"skip {it.id}: no clear water")
            continue
        prob = predict_scene(model, rgb, cfg, device)
        d = extract_detections(prob, valid, a["transform"], a["crs"], inf["threshold"], inf["min_detection_px"])
        d.insert(0, "scene_id", it.id)
        d.insert(1, "datetime", pd.Timestamp(it.datetime).tz_convert("UTC"))
        dets.append(d)
        sd = out / it.id
        write_cog(sd / "rgb.tif", rgb.transpose(2, 0, 1), a["transform"], a["crs"])
        write_cog(sd / "prob.tif", (prob * 255).astype(np.uint8), a["transform"], a["crs"])
        write_cog(sd / "water.tif", valid.astype(np.uint8), a["transform"], a["crs"], predictor=None)
        scenes.append(dict(scene_id=it.id, datetime=pd.Timestamp(it.datetime).tz_convert("UTC"),
                           cloud_cover=it.properties.get("eo:cloud_cover"), water_frac=float(valid.mean()),
                           n_detections=len(d)))
        print(f"{it.id}: {len(d)} detections")

    pd.DataFrame(scenes).to_csv(out / "scenes.csv", index=False)
    if dets:
        pd.concat(dets, ignore_index=True).to_parquet(out / "detections.parquet", index=False)
    print(f"AIS days needed: {sorted({str(s['datetime'].date()) for s in scenes})}")


if __name__ == "__main__":
    main()
