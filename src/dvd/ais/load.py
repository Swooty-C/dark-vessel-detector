"""Load AIS pings for one area + time window from MarineCadastre daily GeoParquet files.

A single day of U.S. AIS can be several million rows (files up to ~325 MB), so nothing
here loads a whole file:
  * Column projection: only the ~10 columns we use are read.
  * Predicate pushdown: the time filter is pushed into the Parquet reader, so row groups
    outside the window are skipped using their min/max statistics.
  * Streaming: remaining record batches are decoded and bbox-filtered one at a time,
    so peak memory is one batch, not one day.

The schema is detected at runtime (column names are matched case-insensitively), and
positions can come from LAT/LON columns or a WKB `geometry` column.
"""
from __future__ import annotations

import glob as globlib

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.dataset as ds

CANDIDATES = {
    "mmsi": ["mmsi"],
    "time": ["base_date_time", "basedatetime", "timestamp", "datetime", "time"],
    "lat": ["lat", "latitude"],
    "lon": ["lon", "longitude"],
    "geometry": ["geometry", "geom"],
    "sog": ["sog"],
    "cog": ["cog"],
    "heading": ["heading"],
    "length": ["length"],
    "width": ["width"],
    "vessel_type": ["vessel_type", "vesseltype"],
    "name": ["vessel_name", "vesselname"],
}


def resolve_columns(names: list[str]) -> dict[str, str]:
    lower = {n.lower(): n for n in names}
    out = {}
    for key, cands in CANDIDATES.items():
        for c in cands:
            if c in lower:
                out[key] = lower[c]
                break
    missing = {"mmsi", "time"} - out.keys()
    if missing or not ({"lat", "lon"} <= out.keys() or "geometry" in out):
        raise ValueError(f"AIS schema not recognised; columns are {names}")
    return out


def _ts_scalar(t: pd.Timestamp, typ: pa.DataType) -> pa.Scalar:
    t = pd.Timestamp(t).tz_convert("UTC") if pd.Timestamp(t).tzinfo else pd.Timestamp(t).tz_localize("UTC")
    if pa.types.is_timestamp(typ) and typ.tz is None:
        t = t.tz_localize(None)
    return pa.scalar(t, type=typ)


def load_ais(source: str, bbox: list[float], t0, t1, batch_rows: int = 500_000) -> pd.DataFrame:
    """Return pings inside bbox [min_lon, min_lat, max_lon, max_lat] and [t0, t1]."""
    files = sorted(globlib.glob(source))
    if not files:
        raise FileNotFoundError(source)
    dataset = ds.dataset(files, format="parquet")
    cols = resolve_columns(dataset.schema.names)
    tcol = cols["time"]
    ttype = dataset.schema.field(tcol).type
    if pa.types.is_timestamp(ttype):
        filt = (pc.field(tcol) >= _ts_scalar(t0, ttype)) & (pc.field(tcol) <= _ts_scalar(t1, ttype))
    else:  # string timestamps: filter after parsing
        filt = None
    use_geom = not ({"lat", "lon"} <= cols.keys())
    if not use_geom:
        lo, la = cols["lon"], cols["lat"]
        bfilt = (pc.field(lo) >= bbox[0]) & (pc.field(lo) <= bbox[2]) & (pc.field(la) >= bbox[1]) & (pc.field(la) <= bbox[3])
        filt = bfilt if filt is None else filt & bfilt

    wanted = [v for k, v in cols.items() if not (use_geom and k in ("lat", "lon"))]
    frames = []
    for b in dataset.to_batches(columns=wanted, filter=filt, batch_size=batch_rows):
        df = b.to_pandas()
        if df.empty:
            continue
        df = df.rename(columns={v: k for k, v in cols.items()})
        if use_geom:
            import shapely

            xy = shapely.get_coordinates(shapely.from_wkb(df.pop("geometry").to_numpy()))
            df["lon"], df["lat"] = xy[:, 0], xy[:, 1]
            df = df[(df.lon >= bbox[0]) & (df.lon <= bbox[2]) & (df.lat >= bbox[1]) & (df.lat <= bbox[3])]
        frames.append(df)
    keep = ["mmsi", "time", "lat", "lon", "sog", "cog", "heading", "length", "width", "vessel_type", "name"]
    if not frames:
        return pd.DataFrame(columns=keep)
    out = pd.concat(frames, ignore_index=True)
    out["time"] = pd.to_datetime(out["time"], utc=True)
    out = out[(out.time >= pd.Timestamp(t0)) & (out.time <= pd.Timestamp(t1))]
    for c in keep:
        if c not in out:
            out[c] = np.nan
    return out[keep].sort_values(["mmsi", "time"]).reset_index(drop=True)
