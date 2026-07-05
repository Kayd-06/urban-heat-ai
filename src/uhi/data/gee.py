"""Real satellite/reanalysis loader via Google Earth Engine.

Fetches, for an arbitrary AOI, the same driver stack the synthetic generator
produces — so the rest of the pipeline is unchanged. Datasets (all named in
the problem statement):

  LST                 Landsat 8 C2 L2  ST_B10          (scaled to degC)
  NDVI, albedo        Landsat 8 C2 L2  SR bands        (albedo: Liang 2001)
  LULC                ESA WorldCover v200             (remapped to 5 classes)
  built fraction      JRC GHSL GHS_BUILT_S            (m2 -> fraction)
  building height     JRC GHSL GHS_BUILT_H
  air temp / RH / wind ERA5-Land monthly aggregate
  distance-to-water   derived from the water class (post-fetch)

Pixels are pulled with `ee.data.computePixels` on a grid affine that matches
our `Grid`, so arrays line up exactly with the analysis grid. Needs a one-time
`earthengine authenticate` and a Google Cloud project id (config: data.gee.project).
"""
from __future__ import annotations

import numpy as np

from ..config import LULC_CLASSES, Grid

_HIGH_VOLUME = "https://earthengine-highvolume.googleapis.com"


def ensure_initialized(cfg: dict) -> None:
    """Initialise Earth Engine, with a clear message if auth is missing."""
    import ee

    project = cfg.get("data", {}).get("gee", {}).get("project")
    try:
        ee.Initialize(project=project, opt_url=_HIGH_VOLUME)
    except Exception as e:  # not authenticated / no project
        raise RuntimeError(
            "Earth Engine is not ready. One-time setup:\n"
            "  1. Create a free account at https://earthengine.google.com\n"
            "  2. Run:  earthengine authenticate\n"
            "  3. Put your Google Cloud project id in config.yaml -> "
            "data.gee.project\n"
            f"(underlying error: {e})"
        ) from e


def build_scene_image(bbox, cfg):
    """Assemble a single multi-band ee.Image of all drivers for the AOI."""
    import ee

    region = ee.Geometry.Rectangle([float(v) for v in bbox])
    g = cfg["data"]["gee"]
    start, end = g["start_date"], g["end_date"]

    # --- Landsat 8: LST, NDVI, albedo (cloud-masked median) -----------
    def prep(img):
        qa = img.select("QA_PIXEL")
        clear = (qa.bitwiseAnd(1 << 3).eq(0)      # cloud
                 .And(qa.bitwiseAnd(1 << 4).eq(0)))  # cloud shadow
        sr = img.select("SR_B.").multiply(0.0000275).add(-0.2)
        lst = img.select("ST_B10").multiply(0.00341802).add(149.0).subtract(273.15)
        b = {f"b{i}": sr.select(f"SR_B{i}") for i in range(2, 8)}
        ndvi = b["b5"].subtract(b["b4"]).divide(
            b["b5"].add(b["b4"]).add(1e-6))
        albedo = sr.expression(
            "0.356*b2+0.130*b4+0.373*b5+0.085*b6+0.072*b7-0.0018", b)
        return (ee.Image.cat([lst.rename("lst"), ndvi.rename("ndvi"),
                              albedo.rename("albedo")])
                .updateMask(clear))

    l8 = (ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
          .filterBounds(region).filterDate(start, end)
          .filter(ee.Filter.lt("CLOUD_COVER", 60)).map(prep).median())

    # --- Land cover -> our 5 classes ----------------------------------
    wc = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
    #    WC: 10 tree 20 shrub 30 grass 40 crop 50 built 60 bare 70 snow
    #        80 water 90 wetland 95 mangrove 100 moss
    lulc = wc.remap([10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100],
                    [1,  1,  1,  1,  2,  4,  4,  0,  0,  1,  4]).rename("lulc")

    # --- Urban morphology (GHSL) --------------------------------------
    # GHSL images are addressed by year via the asset id (no 'year' property).
    built_s = (ee.Image("JRC/GHSL/P2023A/GHS_BUILT_S/2020")
               .select("built_surface"))
    built_frac = built_s.divide(10000.0).clamp(0, 1).rename("built_frac")
    height = (ee.ImageCollection("JRC/GHSL/P2023A/GHS_BUILT_H")
              .first().select("built_height").rename("bldg_height"))
    # Distinguish high-rise built-up using height.
    lulc = lulc.where(lulc.eq(2).And(height.gt(15)), 3)
    # Sky-view-factor proxy from built fraction & height.
    svf = (ee.Image(1).subtract(built_frac.multiply(0.4))
           .subtract(height.multiply(0.005)).clamp(0.2, 1.0).rename("svf"))

    # --- Meteorology (ERA5-Land monthly mean over the window) ---------
    era = (ee.ImageCollection("ECMWF/ERA5_LAND/MONTHLY_AGGR")
           .filterDate(start, end).mean())
    air = era.select("temperature_2m").subtract(273.15).rename("air_temp")
    dew = era.select("dewpoint_temperature_2m").subtract(273.15)
    rh = (air.expression(
        "100*exp(17.625*Td/(243.04+Td))/exp(17.625*T/(243.04+T))",
        {"T": air, "Td": dew}).clamp(1, 100).rename("rh"))
    wind = (era.select("u_component_of_wind_10m")
            .hypot(era.select("v_component_of_wind_10m")).rename("wind"))
    solar = ee.Image.constant(1.0).rename("solar")

    return (ee.Image.cat([l8, lulc, built_frac, height, svf,
                          air, rh, wind, solar])
            .toFloat().clip(region))


def _compute_pixels(image, grid: Grid) -> dict:
    """Fetch the multi-band image onto `grid` as a dict of 2-D arrays."""
    import ee

    c, a, _b, f, _d, e = grid.transform()   # lon=c+a*col, lat=f+e*row
    request = {
        "expression": image,
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": grid.ncols, "height": grid.nrows},
            "affineTransform": {
                "scaleX": a, "shearX": 0.0, "translateX": c,
                "shearY": 0.0, "scaleY": e, "translateY": f,
            },
            "crsCode": "EPSG:4326",
        },
    }
    arr = ee.data.computePixels(request)     # structured array (H, W)
    return {name: np.asarray(arr[name], dtype=float) for name in arr.dtype.names}


def load_gee_scene(cfg: dict, grid: Grid) -> dict:
    from .loaders import _DEFAULTS, _dist_water_from_lulc

    ensure_initialized(cfg)
    image = build_scene_image(grid.bbox, cfg)
    bands = _compute_pixels(image, grid)

    lulc = np.rint(np.nan_to_num(bands.pop("lulc"), nan=4, posinf=4, neginf=4))
    lulc = np.clip(lulc, 0, 4).astype(np.int16)
    scene = {"grid": grid, "lulc": lulc, "lst": bands.pop("lst"),
             "meta": {"source": "gee", "bbox": list(grid.bbox)}}
    for key, arr in bands.items():
        scene[key] = arr
    scene["dist_water"] = _dist_water_from_lulc(lulc, grid)

    # Sanitise every driver. Masked / no-coverage pixels can come back not
    # just as inf/NaN but as out-of-range sentinels (e.g. an all-masked LST
    # pixel becomes ~-124 C from the scaling formula). We flag anything
    # non-finite OR outside a physical range as invalid, then fill it with the
    # field median (or a default if the whole band is empty).
    plausible = {
        "lst": (-30.0, 80.0), "ndvi": (-1.0, 1.0), "albedo": (0.0, 1.0),
        "built_frac": (0.0, 1.0), "bldg_height": (0.0, 300.0),
        "svf": (0.0, 1.0), "air_temp": (-40.0, 60.0), "rh": (0.0, 100.0),
        "wind": (0.0, 60.0), "solar": (0.0, 2.0), "dist_water": (0.0, 1e6),
    }
    lst0 = np.asarray(scene["lst"], float)
    lo, hi = plausible["lst"]
    if not (np.isfinite(lst0) & (lst0 >= lo) & (lst0 <= hi)).any():
        raise RuntimeError(
            "No valid Landsat LST for this area/date window. Try a larger "
            "area, or widen data.gee.start_date/end_date in config.yaml.")
    for key, (lo, hi) in plausible.items():
        v = np.asarray(scene[key], dtype=float)
        v[~np.isfinite(v) | (v < lo) | (v > hi)] = np.nan
        median = np.nanmedian(v)
        if not np.isfinite(median):                 # whole band was empty
            median = float(_DEFAULTS.get(key, 0.0))
        v[np.isnan(v)] = median
        scene[key] = v
    return scene
