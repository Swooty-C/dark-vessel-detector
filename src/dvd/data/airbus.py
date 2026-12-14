"""Airbus Ship Detection dataset (192,556 x 768x768 RGB, labels as RLE).

Large-data handling:
  * The label CSV (~230k rows) is grouped once into an image -> [rle, ...] index and cached
    as Parquet, so later runs start in seconds.
  * ~78% of images contain no ships. We keep a configurable fraction of empty images and
    all ship images, which cuts disk reads per epoch by ~4x without losing positives.
  * Images are read lazily per item (never all in memory); DataLoader workers parallelize I/O.
  * Train/val split is by image, stratified on ship / no-ship.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .gsd import degrade_to_gsd, drop_small_ships
from .rle import masks_union

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:  # allow non-torch utilities/tests to import this module
    torch = None
    Dataset = object


def build_index(airbus_dir: str | Path) -> pd.DataFrame:
    """Return one row per image: ImageId, rles (list[str]), n_ships. Cached to Parquet."""
    airbus_dir = Path(airbus_dir)
    cache = airbus_dir / "index.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = pd.read_csv(airbus_dir / "train_ship_segmentations_v2.csv")
    df["EncodedPixels"] = df["EncodedPixels"].fillna("")
    idx = (
        df.groupby("ImageId")["EncodedPixels"]
        .agg(lambda s: [r for r in s if r])
        .reset_index()
        .rename(columns={"EncodedPixels": "rles"})
    )
    idx["n_ships"] = idx["rles"].str.len()
    idx.to_parquet(cache, index=False)
    return idx


def split_index(idx: pd.DataFrame, empty_fraction: float, val_fraction: float, seed: int):
    rng = np.random.default_rng(seed)
    ships = idx[idx.n_ships > 0]
    empty = idx[idx.n_ships == 0]
    empty = empty.sample(frac=empty_fraction, random_state=seed)
    out = []
    for part in (ships, empty):
        mask = rng.random(len(part)) < val_fraction
        out.append((part[~mask], part[mask]))
    train = pd.concat([out[0][0], out[1][0]]).reset_index(drop=True)
    val = pd.concat([out[0][1], out[1][1]]).reset_index(drop=True)
    return train, val


class AirbusShips(Dataset):
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        index: pd.DataFrame,
        image_dir: str | Path,
        input_size: int = 384,
        gsd_cfg: dict | None = None,
        augment: bool = False,
    ):
        self.index = index.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.input_size = input_size
        self.gsd = gsd_cfg or {"enabled": False}
        self.augment = augment

    def __len__(self) -> int:
        return len(self.index)

    def load_raw(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        row = self.index.iloc[i]
        img = cv2.imread(str(self.image_dir / row.ImageId), cv2.IMREAD_COLOR)[:, :, ::-1]  # BGR->RGB
        mask = masks_union(row.rles, img.shape[:2])
        return np.ascontiguousarray(img), mask

    def prepare(self, img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        g = self.gsd
        if g.get("enabled"):
            img = degrade_to_gsd(img, g["source_m"], g["target_m"])
            mask = drop_small_ships(mask, g["source_m"], g.get("min_ship_length_m", 0))
        if self.augment:
            if np.random.rand() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if np.random.rand() < 0.5:
                img, mask = img[::-1], mask[::-1]
            k = np.random.randint(4)
            img, mask = np.rot90(img, k), np.rot90(mask, k)
        s = self.input_size
        img = cv2.resize(np.ascontiguousarray(img), (s, s), interpolation=cv2.INTER_AREA)
        mask = cv2.resize(np.ascontiguousarray(mask), (s, s), interpolation=cv2.INTER_NEAREST)
        return img, mask

    @classmethod
    def to_tensor(cls, img: np.ndarray):
        x = (img.astype(np.float32) / 255.0 - cls.MEAN) / cls.STD
        return torch.from_numpy(x.transpose(2, 0, 1).copy())

    def __getitem__(self, i: int):
        img, mask = self.prepare(*self.load_raw(i))
        return self.to_tensor(img), torch.from_numpy(mask[None].astype(np.float32))
