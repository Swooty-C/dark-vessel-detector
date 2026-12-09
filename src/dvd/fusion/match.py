"""Fuse satellite detections with AIS to find "dark" vessels.

1. For every MMSI near the scene, estimate where it was at the image timestamp:
   linear interpolation between the pings just before/after, or dead reckoning from
   SOG/COG if only one side is close enough.
2. Build a detection x vessel cost matrix: great-circle distance + a penalty for length
   mismatch (AIS reports length; we measure it from the mask).
3. Solve the assignment globally (Hungarian algorithm) with a distance gate, so two
   ships close together don't both grab the same AIS track.
4. Unmatched detection  -> DARK candidate (ship seen, no AIS).
   Unmatched AIS vessel -> MISSED / possible spoof (AIS says a ship is there, image doesn't),
   only counted if it was over valid water and long enough to be visible at 10 m.

    python -m dvd.fusion.match --config configs/default.yaml
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

EARTH_R = 6_371_008.8
KNOT = 0.514444


def haversine_matrix(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1, lon1, lat2, lon2 = map(np.radians, (np.asarray(lat1)[:, None], np.asarray(lon1)[:, None],
                                               np.asarray(lat2)[None, :], np.asarray(lon2)[None, :]))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def dead_reckon(lat, lon, sog_kn, cog_deg, dt_s):
    d = (0.0 if pd.isna(sog_kn) else sog_kn) * KNOT * dt_s
    c = np.radians(0.0 if pd.isna(cog_deg) else cog_deg)
    dlat = d * np.cos(c) / EARTH_R
    dlon = d * np.sin(c) / (EARTH_R * np.cos(np.radians(lat)))
    return lat + np.degrees(dlat), lon + np.degrees(dlon)


def positions_at(ais: pd.DataFrame, t_img: pd.Timestamp, window_min: float, max_dr_min: float) -> pd.DataFrame:
    """One estimated position per MMSI at `t_img`."""
    t_img = pd.Timestamp(t_img)
    rows = []
    for mmsi, g in ais.groupby("mmsi", sort=False):
        g = g.sort_values("time")
        dt = (g.time - t_img).dt.total_seconds().to_numpy()
        before, after = np.where(dt <= 0)[0], np.where(dt > 0)[0]
        b = g.iloc[before[-1]] if len(before) else None
        a = g.iloc[after[0]] if len(after) else None
        db = -dt[before[-1]] if b is not None else np.inf
        da = dt[after[0]] if a is not None else np.inf
        w = window_min * 60
        if b is not None and a is not None and db <= w and da <= w:
            f = db / (db + da) if (db + da) > 0 else 0.0
            lat, lon = b.lat + f * (a.lat - b.lat), b.lon + f * (a.lon - b.lon)
            method, gap = "interp", min(db, da)
        elif min(db, da) <= max_dr_min * 60:
            src, sgn, gap = (b, 1, db) if db <= da else (a, -1, da)
            lat, lon = dead_reckon(src.lat, src.lon, src.sog, src.cog, sgn * gap)
            method = "dead_reckon"
        else:
            continue
        ref = b if b is not None else a
        rows.append(dict(mmsi=mmsi, lat=lat, lon=lon, gap_min=gap / 60, method=method,
                         length=ref.length, vessel_type=ref.vessel_type, name=ref["name"], sog=ref.sog))
    return pd.DataFrame(rows, columns=["mmsi", "lat", "lon", "gap_min", "method", "length",
                                       "vessel_type", "name", "sog"])


def match(dets: pd.DataFrame, vessels: pd.DataFrame, gate_m: float, length_weight: float = 2.0):
    """Returns (dets with status/mmsi/dist_m, vessels with status)."""
    dets = dets.copy()
    vessels = vessels.copy()
    dets["status"], dets["mmsi"], dets["match_dist_m"] = "dark", pd.NA, np.nan
    vessels["status"] = "undetected"
    if len(dets) == 0 or len(vessels) == 0:
        return dets, vessels
    dist = haversine_matrix(dets.lat, dets.lon, vessels.lat, vessels.lon)
    cost = dist.copy()
    if length_weight:
        dl = np.abs(dets.length_m.to_numpy()[:, None] - vessels.length.astype(float).to_numpy()[None, :])
        cost += length_weight * np.nan_to_num(dl, nan=0.0)
    cost[dist > gate_m] = 1e9
    r, c = linear_sum_assignment(cost)
    ok = dist[r, c] <= gate_m
    r, c = r[ok], c[ok]
    di, vi = dets.index[r], vessels.index[c]
    dets.loc[di, "status"] = "matched"
    dets.loc[di, "mmsi"] = vessels.loc[vi, "mmsi"].to_numpy()
    dets.loc[di, "match_dist_m"] = dist[r, c]
    vessels.loc[vi, "status"] = "detected"
    return dets, vessels


def _on_water(vessels: pd.DataFrame, water_tif: Path) -> np.ndarray:
    if not water_tif.exists() or vessels.empty:
        return np.ones(len(vessels), bool)
    import rasterio
    from rasterio.warp import transform as wt

    with rasterio.open(water_tif) as src:
        xs, ys = wt("EPSG:4326", src.crs, vessels.lon.tolist(), vessels.lat.tolist())
        vals = np.array([v[0] for v in src.sample(zip(xs, ys))])
    return vals > 0


def main() -> None:
    from ..ais.load import load_ais
    from ..config import cli_config

    cfg, _ = cli_config("fuse detections with AIS")
    inf, ais_cfg, fz = cfg["inference"], cfg["ais"], cfg["fusion"]
    s2 = Path(inf["out_dir"])
    out = Path(fz["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    scenes = pd.read_csv(s2 / "scenes.csv", parse_dates=["datetime"])
    dets_all = pd.read_parquet(s2 / "detections.parquet")
    min_len = cfg["gsd"].get("min_ship_length_m", 0)

    det_out, ves_out, summary = [], [], []
    for sc in scenes.itertuples():
        t = pd.Timestamp(sc.datetime)
        w = pd.Timedelta(minutes=ais_cfg["time_window_min"])
        ais = load_ais(ais_cfg["parquet_glob"], inf["bbox"], t - w, t + w)
        vessels = positions_at(ais, t, ais_cfg["time_window_min"], ais_cfg["max_dead_reckon_min"])
        vessels = vessels[_on_water(vessels, s2 / sc.scene_id / "water.tif")]
        # Small craft can't be seen at 10 m; don't count them as "missed".
        vessels = vessels[vessels.length.fillna(0).astype(float) >= min_len]
        d = dets_all[dets_all.scene_id == sc.scene_id].reset_index(drop=True)
        d, v = match(d, vessels.reset_index(drop=True), fz["gate_m"], fz["length_weight"])
        v.insert(0, "scene_id", sc.scene_id)
        det_out.append(d)
        ves_out.append(v)
        summary.append(dict(scene_id=sc.scene_id, datetime=str(t), detections=len(d),
                            matched=int((d.status == "matched").sum()), dark=int((d.status == "dark").sum()),
                            ais_vessels=len(v), ais_undetected=int((v.status == "undetected").sum())))
        print(summary[-1])

    pd.concat(det_out, ignore_index=True).to_parquet(out / "detections.parquet", index=False)
    pd.concat(ves_out, ignore_index=True).to_parquet(out / "ais_positions.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
