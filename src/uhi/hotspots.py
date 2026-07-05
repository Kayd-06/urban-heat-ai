"""Heat-stress index and spatial hotspot detection.

Two layers:
  * `heat_stress_index` combines the satellite surface signal (LST) with the
    meteorological heat load (NOAA heat index from air temperature +
    humidity) into a single apparent heat-stress raster in degC.
  * `detect_hotspots` flags statistically-significant hot clusters using the
    Getis-Ord Gi* local statistic, intersected with a high-percentile
    threshold so a "hotspot" is both hot *and* spatially clustered.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter


def noaa_heat_index_c(t_air_c: np.ndarray, rh: np.ndarray) -> np.ndarray:
    """NOAA Rothfusz heat index (apparent temperature), degC in/out."""
    t = t_air_c * 9.0 / 5.0 + 32.0  # to Fahrenheit
    rh = np.clip(rh, 0, 100)
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh
          - 0.22475541 * t * rh - 6.83783e-3 * t * t
          - 5.481717e-2 * rh * rh + 1.22874e-3 * t * t * rh
          + 8.5282e-4 * t * rh * rh - 1.99e-6 * t * t * rh * rh)
    # Below ~80F the regression is invalid; fall back to a simpler form.
    simple = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + rh * 0.094)
    hi = np.where(t < 80.0, simple, hi)
    return (hi - 32.0) * 5.0 / 9.0  # back to Celsius


def heat_stress_index(scene: dict, w_lst: float = 0.6) -> np.ndarray:
    """Composite apparent heat-stress raster (degC).

    A convex blend of the surface radiant load (LST) and the air heat index.
    `w_lst` weights the satellite surface signal vs the meteorological load.
    """
    lst = np.asarray(scene["lst"], float)
    hi = noaa_heat_index_c(np.asarray(scene["air_temp"], float),
                           np.asarray(scene["rh"], float))
    return w_lst * lst + (1.0 - w_lst) * hi


def getis_ord_gi_star(x: np.ndarray, radius: int = 3) -> np.ndarray:
    """Getis-Ord Gi* z-scores for raster `x` with a square neighbourhood."""
    x = np.asarray(x, float)
    n = x.size
    k = 2 * radius + 1
    w_count = k * k                      # binary weights incl. self
    local_sum = uniform_filter(x, size=k, mode="reflect") * w_count
    xbar = x.mean()
    s = x.std()
    num = local_sum - xbar * w_count
    den = s * np.sqrt((n * w_count - w_count ** 2) / (n - 1))
    return num / (den + 1e-12)


def detect_hotspots(scene: dict, cfg: dict) -> dict:
    """Return hotspot layers: {hsi, gi_z, threshold_mask, hotspot_mask}."""
    hcfg = cfg["hotspots"]
    hsi = heat_stress_index(scene)
    grid = scene["grid"]
    hsi2d = hsi.reshape(grid.shape)

    thr = np.percentile(hsi2d, hcfg["percentile"])
    threshold_mask = hsi2d >= thr

    gi_z = getis_ord_gi_star(hsi2d, radius=hcfg["gi_radius"])
    gi_mask = gi_z >= hcfg["gi_z"]

    hotspot_mask = threshold_mask & gi_mask
    return {
        "hsi": hsi2d,
        "gi_z": gi_z,
        "threshold": float(thr),
        "threshold_mask": threshold_mask,
        "gi_mask": gi_mask,
        "hotspot_mask": hotspot_mask,
    }
