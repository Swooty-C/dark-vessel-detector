import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely

from dvd.ais.load import load_ais
from dvd.fusion.match import dead_reckon, haversine_matrix, match, positions_at

T = pd.Timestamp("2024-03-10 16:50:00", tz="UTC")


def pings(mmsi, lat0, lon0, dlat_per_min, minutes, length, sog=10.0, cog=0.0):
    return pd.DataFrame(dict(
        mmsi=mmsi, time=[T + pd.Timedelta(minutes=m) for m in minutes],
        lat=[lat0 + dlat_per_min * m for m in minutes], lon=lon0, sog=sog, cog=cog, heading=cog,
        length=length, width=30, vessel_type=80, name=f"V{mmsi}"))


@pytest.fixture
def ais():
    return pd.concat([
        pings(1, 29.40, -94.90, 0.001, [-6, 4], 250),   # interpolated
        pings(2, 29.50, -94.80, 0.0, [-3], 180),          # dead-reckoned from one ping
        pings(3, 29.60, -94.70, 0.0, [-2, 2], 120),       # in AIS but not in the image
        pings(4, 29.30, -94.95, 0.0, [-90], 100),         # stale -> ignored
    ], ignore_index=True)


def test_haversine_one_degree_lat():
    assert haversine_matrix([0], [0], [1], [0])[0, 0] == pytest.approx(111_195, rel=1e-3)


def test_dead_reckon_north():
    lat, lon = dead_reckon(29.0, -95.0, 10, 0, 3600)  # 10 kn for 1 h ~ 18.52 km north
    assert haversine_matrix([29.0], [-95.0], [lat], [lon])[0, 0] == pytest.approx(18_520, rel=1e-3)


def test_positions_at(ais):
    v = positions_at(ais, T, window_min=30, max_dr_min=10).set_index("mmsi")
    assert set(v.index) == {1, 2, 3}
    assert v.loc[1, "method"] == "interp" and v.loc[1, "lat"] == pytest.approx(29.40, abs=1e-9)
    assert v.loc[2, "method"] == "dead_reckon"


def test_match_finds_dark_and_undetected(ais):
    v = positions_at(ais, T, 30, 10)
    dets = pd.DataFrame(dict(lat=[29.4005, 29.5097, 29.7000], lon=[-94.9002, -94.8001, -94.6000],
                             length_m=[240, 170, 90], score=[0.9, 0.8, 0.85]))
    d, vv = match(dets, v, gate_m=400)
    assert d.status.tolist() == ["matched", "matched", "dark"]
    assert d.mmsi.tolist()[:2] == [1, 2]
    assert vv.set_index("mmsi").loc[3, "status"] == "undetected"


def test_match_resolves_competition():
    """Two detections near one vessel: only the closest one should get it."""
    v = pd.DataFrame(dict(mmsi=[7], lat=[29.0], lon=[-95.0], length=[200]))
    dets = pd.DataFrame(dict(lat=[29.0003, 29.0010], lon=[-95.0, -95.0], length_m=[200, 200], score=[1, 1]))
    d, _ = match(dets, v, gate_m=400)
    assert d.status.tolist() == ["matched", "dark"]


def _write(tmp_path, ais, geometry: bool):
    df = ais.rename(columns={"time": "base_date_time", "name": "vessel_name"})
    if geometry:
        df["geometry"] = shapely.to_wkb(shapely.points(df.lon, df.lat))
        df = df.drop(columns=["lat", "lon"])
    p = tmp_path / ("geo.parquet" if geometry else "flat.parquet")
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p, row_group_size=2)
    return str(p)


@pytest.mark.parametrize("geometry", [False, True])
def test_load_ais_filters(tmp_path, ais, geometry):
    path = _write(tmp_path, ais, geometry)
    out = load_ais(path, [-95.0, 29.35, -94.75, 29.55], T - pd.Timedelta(minutes=30), T + pd.Timedelta(minutes=30))
    assert set(out.mmsi) == {1, 2}  # 3 outside bbox, 4 outside time window
    assert out.time.dt.tz is not None
