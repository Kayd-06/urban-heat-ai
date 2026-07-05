"""Configuration loading and the spatial `Grid` definition."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# LULC class encoding used consistently across the whole framework.
LULC_CLASSES = {
    "water": 0,
    "vegetation": 1,
    "built_low": 2,     # low-rise / residential built-up
    "built_high": 3,    # high-rise / dense built-up
    "bare": 4,          # bare soil / impervious open
}
LULC_NAMES = {v: k for k, v in LULC_CLASSES.items()}
LULC_COLORS = {
    0: "#2c7fb8",   # water  - blue
    1: "#31a354",   # vegetation - green
    2: "#fdae6b",   # built_low - orange
    3: "#d7301f",   # built_high - red
    4: "#d9d9d9",   # bare - grey
}


# Preset study areas: WGS84 bbox [min_lon, min_lat, max_lon, max_lat] and a
# per-city seed so each synthetic scene has a distinct urban layout.
CITY_PRESETS = {
    "Delhi":     {"bbox": [77.00, 28.45, 77.35, 28.75], "seed": 42},
    "Mumbai":    {"bbox": [72.78, 18.90, 72.99, 19.27], "seed": 7},
    "Ahmedabad": {"bbox": [72.47, 22.95, 72.71, 23.15], "seed": 13},
    "Bengaluru": {"bbox": [77.48, 12.86, 77.75, 13.10], "seed": 21},
    "Kolkata":   {"bbox": [88.28, 22.48, 88.44, 22.66], "seed": 33},
    "Hyderabad": {"bbox": [78.35, 17.32, 78.58, 17.52], "seed": 51},
    "Chennai":   {"bbox": [80.16, 12.95, 80.32, 13.16], "seed": 64},
    "Jaipur":    {"bbox": [75.72, 26.80, 75.90, 26.98], "seed": 77},
}


def apply_area(cfg: dict, label: str, bbox, seed: int) -> dict:
    """Return a copy of `cfg` retargeted to an arbitrary AOI (bbox + seed)."""
    import copy
    cfg = copy.deepcopy(cfg)
    cfg["aoi"]["city"] = label
    cfg["aoi"]["bbox"] = list(bbox)
    cfg["project"]["seed"] = int(seed)
    return cfg


def apply_city(cfg: dict, city: str) -> dict:
    """Return a copy of `cfg` retargeted to a preset city (bbox + seed)."""
    preset = CITY_PRESETS[city]
    return apply_area(cfg, city, preset["bbox"], preset["seed"])


def load_config(path: str | Path = "config/config.yaml") -> dict[str, Any]:
    """Load the YAML config, resolving it relative to the project root."""
    path = Path(path)
    if not path.exists():
        # allow running from anywhere inside the repo
        here = Path(__file__).resolve()
        root = here.parents[2]
        path = root / "config" / "config.yaml"
    with open(path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


@dataclass
class Grid:
    """A regular lon/lat raster grid for the area of interest.

    Uses a simple equirectangular metres-per-degree approximation to size
    the grid from the requested resolution — good enough for a city-scale
    AOI and keeps the synthetic pipeline dependency-free.
    """

    city: str
    bbox: tuple[float, float, float, float]  # min_lon, min_lat, max_lon, max_lat
    nrows: int
    ncols: int
    resolution_m: float

    @classmethod
    def from_config(cls, cfg: dict) -> "Grid":
        aoi = cfg["aoi"]
        min_lon, min_lat, max_lon, max_lat = aoi["bbox"]
        res = float(aoi["resolution_m"])
        lat_mid = 0.5 * (min_lat + max_lat)
        m_per_deg_lat = 111_320.0
        m_per_deg_lon = 111_320.0 * math.cos(math.radians(lat_mid))
        width_m = (max_lon - min_lon) * m_per_deg_lon
        height_m = (max_lat - min_lat) * m_per_deg_lat
        ncols = max(2, int(round(width_m / res)))
        nrows = max(2, int(round(height_m / res)))
        cap = int(aoi.get("max_pixels", 200))
        if max(nrows, ncols) > cap:
            scale = cap / max(nrows, ncols)
            nrows = max(2, int(nrows * scale))
            ncols = max(2, int(ncols * scale))
        return cls(aoi["city"], tuple(aoi["bbox"]), nrows, ncols, res)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.nrows, self.ncols)

    def lon_lat_mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (lon, lat) 2-D arrays of pixel centre coordinates."""
        min_lon, min_lat, max_lon, max_lat = self.bbox
        lons = np.linspace(min_lon, max_lon, self.ncols)
        lats = np.linspace(max_lat, min_lat, self.nrows)  # north at row 0
        return np.meshgrid(lons, lats)

    def transform(self) -> tuple[float, float, float, float, float, float]:
        """GDAL-style affine geotransform (for optional GeoTIFF export)."""
        min_lon, min_lat, max_lon, max_lat = self.bbox
        px = (max_lon - min_lon) / self.ncols
        py = (max_lat - min_lat) / self.nrows
        # (c, a, b, f, d, e) -> lon = c + a*col, lat = f + e*row
        return (min_lon, px, 0.0, max_lat, 0.0, -py)
