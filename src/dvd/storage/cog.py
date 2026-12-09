"""Raster storage as Cloud-Optimized GeoTIFF (COG).

COGs are internally tiled with overviews, so a viewer or a later pipeline stage can read
a small window over HTTP without downloading the whole file. We store model outputs as
uint8 (probability * 255): a 4x size cut vs float32 before any codec runs, with
quantization error (<0.002) far below any threshold we care about.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import rasterio


def write_cog(path: str | Path, arr: np.ndarray, transform, crs, compress: str = "ZSTD",
              nodata=None, predictor: int | None = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if arr.ndim == 2:
        arr = arr[None]
    profile = dict(
        driver="COG", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
        dtype=arr.dtype, crs=crs, transform=transform, compress=compress, nodata=nodata,
        blocksize=256, overview_resampling="average",
    )
    if predictor and compress.upper() in {"ZSTD", "DEFLATE", "LZW"}:
        profile["predictor"] = predictor
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arr)
    return path


def codec_sizes(arr: np.ndarray, transform, crs, codecs=("NONE", "LZW", "DEFLATE", "ZSTD")) -> dict[str, int]:
    """Bytes on disk for the same raster under different COG codecs."""
    sizes = {}
    with tempfile.TemporaryDirectory() as d:
        for c in codecs:
            p = write_cog(Path(d) / f"{c}.tif", arr, transform, crs, compress=c,
                          predictor=None if c == "NONE" else 2)
            sizes[c] = os.path.getsize(p)
    return sizes
