"""LiDAR intake: spatial point-cloud profiles into the existing Closed Loop rotation engine."""
from __future__ import annotations

import hashlib
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from closedloop import lidar as L  # noqa: E402
from closedloop import rotation as R  # noqa: E402
from closedloop import globe as G  # noqa: E402
from closedloop import embed as EM  # noqa: E402
from closedloop import loglobe as LG  # noqa: E402

st.set_page_config(page_title="LiDAR · Closed Loop", page_icon="🛰️", layout="centered")
st.title("LiDAR → Closed Loop")
st.markdown("Load a **LAS/LAZ** scan or **XYZ CSV**, reduce it to explicit spatial observation profiles, "
            "then apply the existing fixed lenses, EQ and matched-fake tests. "
            "**A spatial bin is not a time step**: apparent cycles are spatial patterns until independently validated.")
st.warning("Privacy: files uploaded to the hosted Streamlit app are processed on that app's server, "
           "not solely on your phone. Use a local deployment for private client or survey data. "
           "This page does not automatically save raw points, coordinate profiles, or results to GitHub.", icon="🔒")

choice = st.radio("Source", ["Synthetic demonstration", "Upload point cloud"], horizontal=True)
limit = st.select_slider("Max sampled points", options=[10_000, 25_000, 50_000, 100_000, 200_000], value=50_000)
bins = st.slider("Equal-width bins per axis", min_value=24, max_value=128, value=48, step=8)
min_count = st.slider("Minimum samples in every bin", 1, 25, 8)
seed = st.number_input("Reproducible seed", min_value=0, max_value=999_999_999, value=20261202)

if choice.startswith("Synthetic"):
    cloud = L.demo_cloud(seed=int(seed))
    source_id = f"demo-{int(seed)}"
    st.caption("This is a known synthetic surface, NOT an actual LiDAR measurement.")
else:
    upload = st.file_uploader("LAS / LAZ / CSV with X,Y,Z", type=["las", "laz", "csv", "txt", "xyz"])
    if upload is None:
        st.info("Choose an observation file to begin. A 6-row CSV excerpt is useful for intake QA, but too small for statistically meaningful spatial profiles.")
        st.stop()
    try:
        raw = upload.getvalue()
        source_id = hashlib.sha256(raw).hexdigest()
        cloud = L.read_cloud(raw, upload.name, max_points=int(limit), seed=int(seed))
    except ValueError as e:
        st.error(str(e))
        st.stop()

st.write("Source", cloud["format"], "· total records", cloud["total_points"],
         "· retained finite XYZ", cloud["sampled_points"],
         "· dropped invalid XYZ", cloud["removed_invalid_xyz"])
st.caption("CRS: " + (cloud["crs"] or "unknown / not supplied") +
           " · coordinate units: native file units, not independently certified. " + cloud["sample_method"])

# Only relative local coordinates in the preview to avoid exposing source easting/northing.
preview = pd.DataFrame({"x-relative": cloud["x"][:10] - np.min(cloud["x"]),
                        "y-relative": cloud["y"][:10] - np.min(cloud["y"]),
                        "Z": cloud["z"][:10]})
with st.expander("Preview (relative XY, 10 sampled points)"):
    st.dataframe(preview, hide_index=True)

try:
    derived = L.profiles(cloud, bins=bins, min_per_bin=min_count)
except ValueError as e:
    st.warning("Intake accepted; analysis withheld: " + str(e))
    st.stop()
for axis, info in derived["axes"].items():
    st.caption(f"{axis.upper()} axis: " + ("usable" if info["valid"] else
               f"blocked ({info.get('underpopulated_bins', '?')} sparse bins; no filled-in measurements)"))
series = derived["series"]
if not series:
    st.warning("Neither axis meets the spatial coverage requirement. Reduce bins or use a complete scan. No invented data was filled.")
    st.stop()

st.subheader("Spatial profiles (ordered positions, not time)")
pick = st.selectbox("Profile", list(series))
st.line_chart(pd.DataFrame({pick: series[pick]}))
st.caption("XZ/YZ aggregation changes perspective, and can change the apparent pattern. Raw XYZ was not altered. "
           "Density, intensity and roughness should be interpreted separately.")

st.subheader("Pass through fixed Closed Loop lenses")
curve_name = st.selectbox("EQ", ["Flat (control)", "Zach's original EQ"])
curve = None if curve_name.startswith("Flat") else R.ZACH_CURVE
n_fakes = st.select_slider("Matched fakes per test", [100, 200, 300, 500], value=200)
run_seed = int(seed)
if st.button("Rotate LiDAR profiles", type="primary"):
    # Intentional: no runlog calls, no writes, no external data connectors.
    with st.spinner("Testing spatial profiles against momentum-matched fakes…"):
        st.session_state["lidar_rotation"] = R.rotate(series, curve=curve, n_fakes=n_fakes,
                                                      bar_pct=99.0, seed=run_seed, max_on=True)
    st.session_state["lidar_rotation_key"] = (source_id, cloud["sampled_points"], bins, min_count, run_seed, curve_name, n_fakes)

res = st.session_state.get("lidar_rotation")
key = (source_id, cloud["sampled_points"], bins, min_count, run_seed, curve_name, n_fakes)
if res and st.session_state.get("lidar_rotation_key") == key:
    st.write(f"{len(res['log'])} test steps · {len(res['survivors'])} exploratory survivors · "
             f"{len(res['luck_pile'])} in luck pile")
    st.caption("Exploratory only. Current engine's individual-step passes are not automatically corrected "
               "for every tested profile, lens, EQ choice or manual parameter search. "
               "The fake generator assumes a 1-D autoregressive process, not a spatial point process.")
    st.dataframe(pd.DataFrame([{k: v for k, v in e.items() if k != "curve"} for e in res["log"]]),
                 hide_index=True)
    st.download_button("Export exploratory rotation log (no raw XYZ)",
                       pd.DataFrame(res["log"]).to_csv(index=False).encode(),
                       file_name="lidar_spatial_rotation_log.csv", mime="text/csv")
    if st.button("Add run to Live globe (this session only)"):
        # Explicit opt-in. The Live globe consumes session_state["live_runs"] only;
        # no shared GitHub log call, and the run contains no raw XYZ points.
        run_id = "LIDAR-" + hashlib.sha256(repr(key).encode()).hexdigest()[:12].upper()
        rec = dict(res, run_id=run_id, logged_at=datetime.now(timezone.utc).isoformat())
        normalized = LG.normalize(rec, "LiDAR session (not saved)", run_id)
        if normalized:
            runs = st.session_state.setdefault("live_runs", [])
            if not any(r["id"] == run_id for r in runs):
                runs.append(normalized)
                st.success("Added to Live globe for this session. Not saved to GitHub.")
            else:
                st.info("This LiDAR run is already in the Live globe session.")

with st.expander("Inspect one profile on the existing plasma globe (visual flags only)"):
    if st.button("Render profile globe"):
        payload, dings = G.band_check(series[pick], curve or R.FLAT, n_fakes=200)
        payload["name"] = pick
        EM.show(G.render(payload), height=470)
        st.caption(f"{len(dings)} displayed flags. A pin is not a certified LiDAR discovery.")

st.caption("No cloud registration, ground classification, vertical datum validation, elevation truth, "
           "epoch differencing or survey accuracy certification is performed. Coordinate-frame and "
           "perception effects must be tested explicitly before claiming a detected change.")
