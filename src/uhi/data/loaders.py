"""Real-ready data loaders.

`load_scene` is the single entry point the pipeline calls. It dispatches on
`config.data.source`:

    "synthetic" -> procedurally generated scene (default, no extra deps)
    "geotiff"   -> aligned local GeoTIFFs (needs rasterio)
    "gee"       -> Google Earth Engine composites (needs earthengine-api)

Real loaders return the *exact same* scene dict schema as the synthetic
generator — same keys, same units — so features / model / scenarios don't
change when you plug in Landsat 8 LST, Sentinel-2 LULC and ERA5. The GeoTIFF
loader expects one file per driver in `data.geotiff_dir`:

    lst.tif ndvi.tif albedo.tif built_frac.tif bldg_height.tif svf.tif
    dist_water.tif air_temp.tif rh.tif wind.tif solar.tif lulc.tif

Any missing continuous driver is filled with a sensible constant so partial
real datasets still run.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import Grid
from .synthetic import DRIVER_KEYS, generate_scene

# Reasonable fill values (SI-ish units) for absent drivers.
_DEFAULTS = {
    "ndvi": 0.2, "albedo": 0.2, "built_frac": 0.3, "bldg_height": 5.0,
    "svf": 0.85, "dist_water": 2000.0, "air_temp": 32.0, "rh": 40.0,
    "wind": 2.5, "solar": 1.0,
}


def load_scene(cfg: dict, grid: Grid) -> dict:
    source = cfg.get("data", {}).get("source", "synthetic")
    if source == "synthetic":
        return generate_scene(grid, seed=cfg["project"]["seed"])
    if source == "geotiff":
        return _load_geotiff_scene(cfg, grid)
    if source == "gee":
        return _load_gee_scene(cfg, grid)
    raise ValueError(f"Unknown data.source: {source!r}")


# --------------------------------------------------------------------------
def _load_geotiff_scene(cfg: dict, grid: Grid) -> dict:
    try:
        import rasterio
        from rasterio.enums import Resampling
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError(
            "data.source='geotiff' needs rasterio. Install with "
            "`pip install rasterio`, or use data.source='synthetic'."
        ) from e

    folder = Path(cfg["data"]["geotiff_dir"])
    H, W = grid.shape

    def read(name, required=False):
        path = folder / f"{name}.tif"
        if not path.exists():
            if required:
                raise FileNotFoundError(f"Required raster not found: {path}")
            return None
        with rasterio.open(path) as ds:
            arr = ds.read(1, out_shape=(H, W), resampling=Resampling.bilinear)
        return arr.astype(float)

    lst = read("lst", required=True)
    lulc = read("lulc")
    if lulc is None:
        # Derive a coarse LULC from NDVI/built if not provided.
        lulc = np.full((H, W), 4, dtype=np.int16)  # bare
    else:
        lulc = np.rint(lulc).astype(np.int16)

    scene = {"grid": grid, "lulc": lulc, "lst": lst,
             "meta": {"source": "geotiff", "dir": str(folder)}}
    for key in DRIVER_KEYS:
        arr = read(key)
        if arr is None and key == "dist_water":
            arr = _dist_water_from_lulc(lulc, grid)
        scene[key] = arr if arr is not None else np.full((H, W), _DEFAULTS[key])
    return scene


def _dist_water_from_lulc(lulc: np.ndarray, grid: Grid) -> np.ndarray:
    """Distance (m) to the nearest water pixel, derived from the LULC map."""
    from scipy.ndimage import distance_transform_edt

    from ..config import LULC_CLASSES
    water = lulc == LULC_CLASSES["water"]
    if not water.any():
        return np.full(lulc.shape, 5_000.0)
    return distance_transform_edt(~water) * grid.resolution_m


# --------------------------------------------------------------------------
def _load_gee_scene(cfg: dict, grid: Grid) -> dict:
    """Real satellite/reanalysis loader — see `uhi.data.gee`."""
    try:
        import ee  # noqa: F401
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError(
            "data.source='gee' needs earthengine-api. Install with "
            "`pip install earthengine-api`, run `earthengine authenticate`, "
            "or use data.source='synthetic'."
        ) from e

    from .gee import load_gee_scene
    return load_gee_scene(cfg, grid)
