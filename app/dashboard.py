"""Streamlit dashboard for the Urban Heat Mitigation AI/ML framework.

    streamlit run app/dashboard.py

Five tabs mirror the framework stages:
  Overview · Hotspots · Drivers · Scenario simulator · Optimisation
Everything is interactive: change the hotspot percentile, budget, or try a
single intervention and watch the predicted cooling update.
"""
from __future__ import annotations

import sys
from pathlib import Path

import folium
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from folium.plugins import Draw
from streamlit_folium import st_folium

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uhi.config import (CITY_PRESETS, LULC_NAMES, Grid,  # noqa: E402
                        apply_area, apply_city, load_config)
from uhi.data import load_scene  # noqa: E402
from uhi.hotspots import detect_hotspots  # noqa: E402
from uhi.model import train_model  # noqa: E402
from uhi.scenarios import optimize_interventions, simulate_intervention  # noqa: E402

st.set_page_config(page_title="Urban Heat AI/ML", layout="wide")


@st.cache_resource(show_spinner="Building scene & training model… "
                               "(first load per area takes ~1–2 min)")
def bootstrap(config_path: str, label: str, bbox: tuple, seed: int,
              source: str = "synthetic", gee_project: str = ""):
    cfg = apply_area(load_config(config_path), label, bbox, seed)
    cfg["data"]["source"] = source
    if gee_project:
        cfg["data"]["gee"]["project"] = gee_project
    grid = Grid.from_config(cfg)
    scene = load_scene(cfg, grid)
    tm = train_model(scene, cfg)
    return cfg, grid, scene, tm


def bbox_seed(bbox) -> int:
    """Deterministic per-area seed so each drawn AOI has a distinct scene."""
    key = tuple(round(v, 3) for v in bbox)
    return abs(hash(key)) % 100000


def heat(arr, title, colorscale="Inferno", zmid=None, label="°C"):
    fig = px.imshow(np.asarray(arr), color_continuous_scale=colorscale,
                    color_continuous_midpoint=zmid,
                    origin="upper", aspect="equal")
    fig.update_layout(title=title, margin=dict(l=0, r=0, t=40, b=0),
                      coloraxis_colorbar_title=label, height=430)
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    return fig


CONFIG_PATH = str(ROOT / "config" / "config.yaml")

st.sidebar.header("Data source")
source = "synthetic" if st.sidebar.radio(
    "Data", ["Synthetic (demo)", "Real satellite (Earth Engine)"],
    label_visibility="collapsed") == "Synthetic (demo)" else "gee"
gee_project = ""
if source == "gee":
    default_project = load_config(CONFIG_PATH).get(
        "data", {}).get("gee", {}).get("project", "")
    gee_project = st.sidebar.text_input(
        "Google Cloud project id", value=default_project,
        help="From your Earth Engine signup. Requires a one-time "
             "`earthengine authenticate` on this machine.")

st.sidebar.header("Study area")
mode = st.sidebar.radio("Choose area by", ["Preset city", "Draw area on map"])

# Resolve the target AOI -> (label, bbox, seed) --------------------------
if mode == "Preset city":
    city = st.sidebar.selectbox("City", list(CITY_PRESETS.keys()), index=0)
    label = city
    bbox = tuple(CITY_PRESETS[city]["bbox"])
    seed = CITY_PRESETS[city]["seed"]
else:
    st.sidebar.caption("Draw a rectangle on the map, then click **Analyze**.")
    aoi = st.session_state.get("drawn_bbox")
    if aoi is None:
        # No area chosen yet: show the picker and stop before the heavy work.
        st.title("🌆 Urban Heat Mitigation - AI/ML + Physics")
        st.subheader("Select an area in India to analyze")
        st.caption("Use the rectangle tool (top-left of the map) to draw an "
                   "area, then click *Analyze this area*.")
        fmap = folium.Map(location=[22.9, 79.5], zoom_start=5,
                          tiles="CartoDB positron")
        Draw(export=False, position="topleft",
             draw_options={"rectangle": True, "polygon": False,
                           "polyline": False, "circle": False,
                           "marker": False, "circlemarker": False},
             edit_options={"edit": False}).add_to(fmap)
        out = st_folium(fmap, height=520, width=None, key="picker")
        drawing = (out or {}).get("last_active_drawing")
        if drawing and drawing.get("geometry", {}).get("type") == "Polygon":
            coords = drawing["geometry"]["coordinates"][0]
            lons = [c[0] for c in coords]
            lats = [c[1] for c in coords]
            bb = (min(lons), min(lats), max(lons), max(lats))
            st.success(f"Selected area: lon [{bb[0]:.3f}, {bb[2]:.3f}], "
                       f"lat [{bb[1]:.3f}, {bb[3]:.3f}]")
            if st.button("✅ Analyze this area", type="primary"):
                st.session_state["drawn_bbox"] = bb
                st.rerun()
        st.stop()
    else:
        label = "Custom AOI"
        bbox = tuple(aoi)
        seed = bbox_seed(bbox)
        if st.sidebar.button("↩ Pick a different area"):
            del st.session_state["drawn_bbox"]
            st.rerun()

if source == "gee" and not gee_project:
    st.title("🌆 Urban Heat Mitigation — AI/ML + Physics")
    st.warning("Enter your **Google Cloud project id** in the sidebar to load "
               "real Earth Engine data (or switch back to *Synthetic*).")
    st.stop()

try:
    cfg, grid, scene, tm = bootstrap(CONFIG_PATH, label, bbox, seed,
                                     source, gee_project)
except Exception as e:
    st.title("🌆 Urban Heat Mitigation — AI/ML + Physics")
    if source == "gee":
        st.error("Couldn't load real Earth Engine data for this area.")
        st.code(str(e))
        st.info("Fix the setup above, or switch **Data source** back to "
                "*Synthetic (demo)* in the sidebar.")
    else:
        st.exception(e)
    st.stop()

st.title("🌆 Urban Heat Mitigation — AI/ML + Physics")
st.caption(f"Study area: **{grid.city}**  ·  bbox "
           f"[{bbox[0]:.3f}, {bbox[1]:.3f}, {bbox[2]:.3f}, {bbox[3]:.3f}]  ·  "
           f"grid {grid.nrows}×{grid.ncols} @ {grid.resolution_m:.0f} m  ·  "
           f"data source: `{cfg['data']['source']}`")

# --- Sidebar controls -----------------------------------------------------
st.sidebar.header("Controls")
percentile = st.sidebar.slider("Hotspot percentile", 80, 99,
                               cfg["hotspots"]["percentile"])
budget = st.sidebar.slider("Intervention budget (cost units)", 100, 3000,
                           int(cfg["optimization"]["budget"]), step=100)
restrict = st.sidebar.checkbox("Restrict interventions to hotspots", True)

cfg["hotspots"]["percentile"] = percentile
cfg["optimization"]["budget"] = budget
cfg["optimization"]["restrict_to_hotspots"] = restrict
hot = detect_hotspots(scene, cfg)

m = tm.metrics
st.sidebar.markdown("---")
st.sidebar.metric("Model R²", f"{m['r2']:.3f}")
st.sidebar.metric("RMSE", f"{m['rmse']:.2f} °C")
st.sidebar.metric("Hotspot pixels", f"{int(hot['hotspot_mask'].sum())}")

tabs = st.tabs(["Overview", "Hotspots", "Drivers",
                "Scenario simulator", "Optimisation"])

# --- Overview -------------------------------------------------------------
with tabs[0]:
    c1, c2 = st.columns(2)
    with c1:
        lulc_fig = px.imshow(scene["lulc"], origin="upper", aspect="equal",
                             color_continuous_scale="Turbo")
        lulc_fig.update_layout(title="Land use / land cover",
                               margin=dict(l=0, r=0, t=40, b=0), height=430)
        lulc_fig.update_xaxes(showticklabels=False)
        lulc_fig.update_yaxes(showticklabels=False)
        st.plotly_chart(lulc_fig, use_container_width=True)
        st.caption("Classes: " + " · ".join(f"{v}={LULC_NAMES[v]}"
                                             for v in sorted(LULC_NAMES)))
    with c2:
        st.plotly_chart(heat(scene["lst"], "Land surface temperature (LST)"),
                        use_container_width=True)
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(heat(scene["ndvi"], "NDVI (vegetation)",
                             colorscale="YlGn", label="NDVI"),
                        use_container_width=True)
    with c4:
        st.plotly_chart(heat(scene["built_frac"], "Built fraction",
                             colorscale="OrRd", label="frac"),
                        use_container_width=True)

# --- Hotspots -------------------------------------------------------------
with tabs[1]:
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(heat(hot["hsi"], "Heat-stress index (LST + heat index)"),
                        use_container_width=True)
    with c2:
        st.plotly_chart(heat(hot["gi_z"], "Getis-Ord Gi* (hot-cluster z-score)",
                             colorscale="RdBu_r", label="z"),
                        use_container_width=True)
    st.plotly_chart(heat(hot["hotspot_mask"].astype(int),
                         "Detected hotspots (hot AND clustered)",
                         colorscale="Reds", label="hotspot"),
                    use_container_width=True)

# --- Drivers --------------------------------------------------------------
with tabs[2]:
    st.subheader("What drives urban heating here?")
    c1, c2 = st.columns(2)
    with c1:
        names = list(tm.importance.keys())[::-1]
        fig = go.Figure(go.Bar(x=[tm.importance[n] for n in names], y=names,
                               orientation="h", marker_color="#d7301f"))
        fig.update_layout(title="ML permutation importance (Δ R²)",
                          height=430, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        pc = tm.prior_contrib
        pn = list(pc.keys())[::-1]
        fig = go.Figure(go.Bar(x=[pc[n] for n in pn], y=pn, orientation="h",
                               marker_color="#2c7fb8"))
        fig.update_layout(title="Physics-prior contribution (°C, standardised)",
                          height=430, margin=dict(l=0, r=0, t=40, b=0))
        st.plotly_chart(fig, use_container_width=True)
    st.info("The **physics prior** keeps causal drivers (e.g. albedo) in the "
            "model even when they barely vary in the data — which is why "
            "cool-roof interventions still show cooling in the next tabs.")

# --- Scenario simulator ---------------------------------------------------
with tabs[3]:
    st.subheader("Simulate a single intervention everywhere it's eligible")
    name = st.selectbox("Intervention", list(cfg["interventions"].keys()),
                        format_func=lambda n: cfg["interventions"][n]["label"])
    spec = cfg["interventions"][name]
    where = hot["hotspot_mask"].ravel() if restrict else None
    sim = simulate_intervention(scene, tm.model, name, cfg, where)
    n_elig = int(sim["eligible"].sum())
    if n_elig == 0:
        st.warning(
            f"**{spec['label']}** applies only to land of type "
            f"`{', '.join(spec['applies_to'])}`, and this area has none of it — "
            "so there is nothing to treat (that's why everything reads 0). "
            "Pick another intervention, or draw an area over a city with that "
            "land type.")
    delta = sim["delta"]
    cooled = delta[sim["eligible"] & (hot["hotspot_mask"] if restrict else True)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Eligible pixels", f"{int(sim['eligible'].sum())}")
    c2.metric("Mean ΔLST", f"{delta[delta < 0].mean():.2f} °C"
              if (delta < 0).any() else "0 °C")
    c3.metric("Max cooling", f"{delta.min():.2f} °C")
    st.plotly_chart(heat(delta, f"Predicted ΔLST — {cfg['interventions'][name]['label']}",
                         colorscale="RdBu", zmid=0, label="Δ°C"),
                    use_container_width=True)

# --- Optimisation ---------------------------------------------------------
with tabs[4]:
    st.subheader("Optimised cooling strategy under budget")
    opt = optimize_interventions(scene, tm.model, hot, cfg)
    s = opt["summary"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Budget spent", f"{s['spent']:.0f}/{s['budget']:.0f}")
    c2.metric("Pixels treated", f"{s['n_treated']}")
    c3.metric("Mean cooling (treated)", f"{s['mean_cooling_treated']:.2f} °C")
    base = hot["hsi"][hot["hotspot_mask"]].mean() if hot["hotspot_mask"].any() else 0
    c4.metric("Hotspot mean HSI", f"{base:.1f} °C")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(heat(opt["assignment"], "Chosen intervention per pixel",
                             colorscale="Turbo", label="type"),
                        use_container_width=True)
    with c2:
        st.plotly_chart(heat(opt["delta_T"], "Achieved cooling ΔLST",
                             colorscale="RdBu", zmid=0, label="Δ°C"),
                        use_container_width=True)

    st.markdown("**Per-intervention allocation**")
    rows = [{"Intervention": v["label"], "Pixels": v["pixels"],
             "Cost": v["cost"], "Mean cooling (°C)": round(v["mean_cooling_degC"], 2)}
            for v in s["per_intervention"].values()]
    st.dataframe(rows, use_container_width=True, hide_index=True)
