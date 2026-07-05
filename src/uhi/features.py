"""Flatten a scene into a tidy feature table for modelling.

Also defines, in one place, the driver features fed to the ML residual
learner and their **monotonic constraints** w.r.t. LST. The constraints are
the second way physics enters the model (the first being the energy-balance
prior): they force, e.g., "more vegetation never predicts a hotter pixel",
which is what makes the simulated cooling interventions trustworthy.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Driver features used by the gradient-boosted residual learner, in order.
FEATURE_COLS = [
    "ndvi", "albedo", "built_frac", "bldg_height", "svf",
    "dist_water", "air_temp", "rh", "wind", "solar",
]

# Monotonic sign of LST w.r.t. each feature (+1 increasing, -1 decreasing,
# 0 unconstrained). Mirrors the physical signs in physics.TERM_SIGNS.
MONOTONIC_CST = {
    "ndvi": -1,        # vegetation cools (evapotranspiration + shade)
    "albedo": -1,      # brighter surface reflects more -> cooler
    "built_frac": +1,  # impervious / anthropogenic -> warmer
    "bldg_height": +1, # thermal mass / storage -> warmer
    "svf": -1,         # open sky -> less canyon trapping -> cooler
    "dist_water": +1,  # farther from water -> warmer
    "air_temp": +1,    # background advection -> warmer
    "rh": 0,           # humidity acts on heat *stress*, weak on LST
    "wind": -1,        # ventilation -> cooler
    "solar": +1,       # more insolation -> warmer
}


def scene_to_frame(scene: dict) -> pd.DataFrame:
    """Return a per-pixel DataFrame with drivers, lulc, lst and coordinates."""
    grid = scene["grid"]
    H, W = grid.shape
    lon, lat = grid.lon_lat_mesh()
    rows, cols = np.mgrid[0:H, 0:W]
    data = {
        "row": rows.ravel(),
        "col": cols.ravel(),
        "lon": lon.ravel(),
        "lat": lat.ravel(),
        "lulc": scene["lulc"].ravel(),
        "lst": scene["lst"].ravel(),
    }
    for col in FEATURE_COLS:
        data[col] = np.asarray(scene[col]).ravel()
    return pd.DataFrame(data)


def monotonic_vector() -> list[int]:
    """Monotonic-constraint vector aligned with FEATURE_COLS."""
    return [MONOTONIC_CST[c] for c in FEATURE_COLS]
