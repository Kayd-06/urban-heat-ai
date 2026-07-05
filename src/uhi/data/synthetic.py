"""Generate a realistic, physically-consistent synthetic urban scene.

The generator produces spatially-coherent driver rasters (LULC, NDVI,
albedo, built fraction, building height, sky-view-factor, meteorology) for
the configured AOI, then synthesises land-surface temperature (LST) as:

    LST = energy_balance_prior(drivers)      # physics (see physics.py)
        + nonlinear_residual(drivers)        # interactions the linear prior misses
        + spatially_correlated_noise         # unresolved local effects

This gives the downstream ML a genuine, partly-nonlinear signal to learn
while remaining physically faithful, so the whole pipeline is exercised
end-to-end without needing real satellite data. The `DRIVER_KEYS` and units
match what the real-ready loaders return, so nothing downstream changes when
you swap in Landsat/Sentinel/ERA5 data.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from ..config import LULC_CLASSES, Grid
from ..physics import PhysicsCoeffs, build_terms, energy_balance_lst, TERM_SIGNS

# Continuous driver rasters produced for every scene (besides the LULC map).
DRIVER_KEYS = [
    "ndvi", "albedo", "built_frac", "bldg_height", "svf",
    "dist_water", "air_temp", "rh", "wind", "solar",
]


def _smooth_noise(rng, shape, sigma):
    """Zero-mean, unit-std spatially-correlated random field."""
    n = gaussian_filter(rng.standard_normal(shape), sigma)
    return (n - n.mean()) / (n.std() + 1e-9)


def _per_class(lulc, mapping, default, rng, noise, sigma=2.0):
    """Assign a base value per LULC class, then add correlated noise."""
    out = np.full(lulc.shape, default, dtype=float)
    for name, val in mapping.items():
        out[lulc == LULC_CLASSES[name]] = val
    out = out + noise * _smooth_noise(rng, lulc.shape, sigma)
    return out


def generate_scene(grid: Grid, seed: int = 42) -> dict:
    """Return a scene dict: {lulc, <drivers...>, lst, grid, meta}."""
    rng = np.random.default_rng(seed)
    H, W = grid.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(float)

    # --- Urbanisation field: dense core + correlated texture ----------
    cy, cx = H * 0.45, W * 0.50
    r2 = ((yy - cy) / (0.36 * H)) ** 2 + ((xx - cx) / (0.36 * W)) ** 2
    core = np.exp(-r2)
    urban = 0.7 * core + 0.55 * _smooth_noise(rng, (H, W), sigma=max(H, W) / 25)
    urban = (urban - urban.min()) / (np.ptp(urban) + 1e-9)

    # --- Water: a winding river + a lake ------------------------------
    river_center = cx + 0.24 * W * np.sin(2 * np.pi * yy / H * 1.25) \
        + 6.0 * _smooth_noise(rng, (H, W), sigma=max(H, W) / 15)
    river = np.abs(xx - river_center) < (0.018 * W + 1.2)
    lake = ((yy - H * 0.76) ** 2 + (xx - W * 0.24) ** 2) < (0.07 * max(H, W)) ** 2
    water = river | lake

    # --- Vegetation patches in the less-urban periphery ---------------
    veg_field = _smooth_noise(rng, (H, W), sigma=max(H, W) / 20)
    veg = (~water) & (urban < 0.42) & (veg_field > 0.35)

    # --- Compose the LULC map -----------------------------------------
    lulc = np.full((H, W), LULC_CLASSES["bare"], dtype=np.int16)
    lulc[urban > 0.45] = LULC_CLASSES["built_low"]
    lulc[urban > 0.72] = LULC_CLASSES["built_high"]
    lulc[veg] = LULC_CLASSES["vegetation"]
    lulc[water] = LULC_CLASSES["water"]

    # --- Derive continuous drivers from LULC (+ correlated noise) -----
    ndvi = _per_class(lulc, {
        "water": 0.02, "vegetation": 0.70, "built_low": 0.22,
        "built_high": 0.10, "bare": 0.15}, 0.15, rng, noise=0.05)
    ndvi = np.clip(ndvi, -0.1, 0.9)

    albedo = _per_class(lulc, {
        "water": 0.06, "vegetation": 0.16, "built_low": 0.20,
        "built_high": 0.15, "bare": 0.28}, 0.20, rng, noise=0.02)
    albedo = np.clip(albedo, 0.03, 0.45)

    built_frac = _per_class(lulc, {
        "water": 0.0, "vegetation": 0.05, "built_low": 0.60,
        "built_high": 0.90, "bare": 0.20}, 0.2, rng, noise=0.05)
    built_frac = np.clip(built_frac, 0.0, 1.0)

    bldg_height = _per_class(lulc, {
        "water": 0.0, "vegetation": 0.0, "built_low": 9.0,
        "built_high": 34.0, "bare": 0.0}, 0.0, rng, noise=3.0)
    bldg_height = np.clip(bldg_height, 0.0, 80.0)

    svf = _per_class(lulc, {
        "water": 0.95, "vegetation": 0.88, "built_low": 0.70,
        "built_high": 0.45, "bare": 0.92}, 0.9, rng, noise=0.03)
    svf = np.clip(svf, 0.2, 1.0)

    # Distance to nearest water pixel (metres).
    if water.any():
        dist_water = distance_transform_edt(~water) * grid.resolution_m
    else:
        dist_water = np.full((H, W), 5_000.0)

    # --- Meteorology: smooth exogenous fields (ERA5-like) -------------
    base_temp = 32.0
    air_temp = base_temp + 1.5 * _smooth_noise(rng, (H, W), sigma=max(H, W) / 8) \
        + 1.0 * (yy / H)  # mild N-S gradient
    # Humidity higher near water.
    water_prox = np.exp(-dist_water / 800.0)
    rh = np.clip(35 + 25 * water_prox + 4 * _smooth_noise(rng, (H, W), max(H, W) / 8),
                 10, 95)
    wind = np.clip(2.5 + 1.2 * _smooth_noise(rng, (H, W), sigma=max(H, W) / 6),
                   0.2, 7.0)
    solar = np.clip(1.0 + 0.03 * _smooth_noise(rng, (H, W), sigma=max(H, W) / 6),
                    0.85, 1.15)

    drivers = dict(ndvi=ndvi, albedo=albedo, built_frac=built_frac,
                   bldg_height=bldg_height, svf=svf, dist_water=dist_water,
                   air_temp=air_temp, rh=rh, wind=wind, solar=solar)

    # --- Synthesise LST: physics prior + nonlinear residual + noise ---
    coeffs = PhysicsCoeffs()
    lst_phys = energy_balance_lst(drivers, coeffs).reshape(H, W)

    # Nonlinear interactions the linear prior cannot represent (give the ML
    # something real to learn). Kept physically sensible.
    canyon = (1 - svf)
    residual = (
        3.0 * built_frac * canyon                     # dense canyons trap extra heat
        - 2.0 * ndvi * water_prox                      # green + near water = extra cool
        + 1.5 * np.maximum(bldg_height / 40.0 - 0.5, 0) ** 2   # tall-cluster effect
    )
    noise = 0.6 * _smooth_noise(rng, (H, W), sigma=1.5) + 0.3 * rng.standard_normal((H, W))
    lst = lst_phys + residual + noise
    # Water bodies are cool and near-uniform: clamp toward air temp.
    lst[lulc == LULC_CLASSES["water"]] = (
        air_temp[lulc == LULC_CLASSES["water"]] - 1.5
        + 0.2 * rng.standard_normal(int((lulc == LULC_CLASSES["water"]).sum()))
    )

    return {
        "grid": grid,
        "lulc": lulc,
        "lst": lst,
        **drivers,
        "meta": {"source": "synthetic", "seed": seed,
                 "phys_coeffs": coeffs.as_vector().tolist(),
                 "phys_signs": TERM_SIGNS.tolist()},
    }
