"""Dark Vessel Detector dashboard.

    streamlit run app/streamlit_app.py
"""
from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

FUSION = Path("outputs/fusion")
COMP = Path("outputs/compression")

st.set_page_config(page_title="Dark Vessel Detector", layout="wide")
st.title("Dark Vessel Detector — Houston Ship Channel")
st.caption("Sentinel-2 ship detections fused with MarineCadastre AIS. Red = seen by satellite, no AIS.")

if not (FUSION / "detections.parquet").exists():
    st.warning("Run `make infer` and `make fuse` first.")
    st.stop()

dets = pd.read_parquet(FUSION / "detections.parquet")
ais = pd.read_parquet(FUSION / "ais_positions.parquet")
scene = st.sidebar.selectbox("Scene", sorted(dets.scene_id.unique()))
min_score = st.sidebar.slider("Min detection score", 0.0, 1.0, 0.5, 0.05)
d = dets[(dets.scene_id == scene) & (dets.score >= min_score)]
a = ais[ais.scene_id == scene]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Detections", len(d))
c2.metric("Matched to AIS", int((d.status == "matched").sum()))
c3.metric("Dark candidates", int((d.status == "dark").sum()))
c4.metric("AIS not seen", int((a.status == "undetected").sum()))

colors = {"matched": [40, 170, 90, 220], "dark": [220, 40, 40, 240]}
d = d.assign(color=d.status.map(colors), radius=d.length_m.clip(lower=60) / 2)
a = a.assign(color=[[30, 110, 220, 160]] * len(a))
view = pdk.ViewState(latitude=d.lat.mean() if len(d) else 29.5, longitude=d.lon.mean() if len(d) else -94.9, zoom=10)
st.pydeck_chart(pdk.Deck(
    map_style=None,
    initial_view_state=view,
    layers=[
        pdk.Layer("ScatterplotLayer", a, get_position="[lon, lat]", get_fill_color="color", get_radius=120,
                  stroked=True, filled=False, line_width_min_pixels=2, pickable=True),
        pdk.Layer("ScatterplotLayer", d, get_position="[lon, lat]", get_fill_color="color",
                  get_radius="radius", radius_min_pixels=4, pickable=True),
    ],
    tooltip={"text": "{status}\nlength: {length_m} m\nscore: {score}\nMMSI: {mmsi}"},
))

st.subheader("Dark candidates")
st.dataframe(d[d.status == "dark"].sort_values("score", ascending=False)[
    ["lat", "lon", "length_m", "width_m", "score"]], use_container_width=True)

if (COMP / "compression_results.csv").exists():
    st.subheader("Compression vs detection quality")
    st.image(str(COMP / "f2_vs_bpp.png"))
    st.dataframe(pd.read_csv(COMP / "compression_results.csv"), use_container_width=True)
