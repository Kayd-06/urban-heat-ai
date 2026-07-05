"""Urban Heat Mitigation AI/ML framework.

A geospatial, physics-informed ML pipeline that:
  1. builds gridded urban-climate drivers (LST, LULC, NDVI, albedo,
     morphology, meteorology) for a study area,
  2. detects urban heat-stress hotspots,
  3. quantifies the drivers of heating,
  4. learns LST dynamics with a physics-informed hybrid model,
  5. simulates and spatially optimises cooling interventions.

The pipeline runs on realistic synthetic data out of the box and exposes
"real-ready" loaders so Landsat / Sentinel / ERA5 rasters can be dropped
in without touching the modelling code.
"""

__version__ = "0.1.0"
