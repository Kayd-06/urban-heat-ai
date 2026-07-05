# Urban Heat Mitigation AI/ML 🌆

A geospatial, **physics-informed** machine-learning framework that identifies
urban heat-stress hotspots, quantifies the drivers of urban heating, models
land-surface-temperature (LST) dynamics, and generates an **optimised,
scenario-based cooling strategy** — *which* intervention to place *where*, and
the *estimated temperature reduction (°C)*.

It runs end-to-end on realistic **synthetic** data out of the box, and is
**real-ready**: switch `data.source` in the config to consume Landsat 8 /
Sentinel-2 / ERA5 rasters without touching the modelling code.

---

## Why physics-informed?

A purely data-driven model learns correlations in the observed data. But the
levers we want to pull — albedo, vegetation, water — sometimes *barely vary* in
a single scene, so a black-box model dismisses them. This framework injects
physics two ways so interventions behave correctly:

1. **Energy-balance prior** — a linear surface-energy-balance model with
   non-negative, physically-signed coefficients (albedo cools, built-up warms…).
2. **Monotonic residual learner** — a gradient-boosted model constrained to be
   monotonic in each driver's physical direction.

Result: raising albedo (cool roofs) *always* cools in the model, even though
albedo is statistically "unimportant" in the data. See the `Drivers` tab / §4
of the notebook for this exact effect.

---

## Pipeline

| Stage | Output | Module |
|---|---|---|
| **Data** | Gridded drivers: LST, LULC, NDVI, albedo, built fraction, building height, sky-view-factor, air temp, humidity, wind | `uhi.data` |
| **Hotspots** | Heat-stress index (LST + NOAA heat index) + Getis-Ord Gi\* clusters | `uhi.hotspots` |
| **Model** | Physics-prior + monotonic GBM residual; R² / RMSE | `uhi.model` |
| **Drivers** | Permutation importance + physical contributions | `uhi.model` |
| **Scenarios** | Per-intervention ΔLST maps | `uhi.scenarios` |
| **Optimisation** | Budget-constrained optimal intervention map (type + place + °C) | `uhi.scenarios` |

---

## Quickstart

A ready-to-use virtual environment already lives in `.venv/` inside this
folder. From the project root (`urban-heat-ai/`), activate it:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```
```bash
# macOS / Linux (or recreate: python -m venv .venv && pip install -r requirements.txt)
source .venv/bin/activate
```

**Run the full pipeline** (writes maps + `report.json` to `outputs/`):

```bash
python scripts/run_pipeline.py            # real Earth Engine data (default)
python scripts/run_pipeline.py synthetic  # offline procedural scene
```

**Launch the interactive dashboard:**

```bash
streamlit run app/dashboard.py          # opens http://localhost:8501
```

In the sidebar you can pick a study area two ways:

* **Preset city** — choose from 8 Indian cities.
* **Draw area on map** — draw a rectangle anywhere in India and click
  *Analyze this area*; the full pipeline runs for exactly that box.

> In synthetic mode a drawn area is a *procedurally-generated* scene at those
> real coordinates (for demonstrating the method), **not** real imagery. Set
> `data.source: geotiff` / `gee` to analyse the real area (see below).

**Rebuild the methodology notebook** (executed, with figures):

```bash
python scripts/build_notebook.py
# -> notebooks/urban_heat_methodology.ipynb
```

**Generate submission figures** (high-res, one per required outcome):

```bash
python scripts/make_figures.py            # real Earth Engine data (default)
python scripts/make_figures.py synthetic  # offline
# -> outputs/figures/fig1..fig6.png
```

> Not activating? Just prefix commands with the venv Python, e.g.
> `.venv\Scripts\python.exe scripts/run_pipeline.py`

---

## Configuration

Everything lives in [`config/config.yaml`](config/config.yaml). Highlights:

```yaml
aoi:
  city: "Delhi"
  bbox: [77.00, 28.45, 77.35, 28.75]   # change city = change this
  resolution_m: 100
data:
  source: "synthetic"                   # synthetic | geotiff | gee
interventions: ...                      # add/edit cooling measures
optimization:
  budget: 800                           # total cost units to allocate
```

Change the `bbox`/`city` to target any city; change `data.source` to plug in
real data.

---

## Using real data

The loaders in [`uhi.data.loaders`](src/uhi/data/loaders.py) return the *same*
scene schema as the synthetic generator, so nothing downstream changes.

### Real satellite data via Google Earth Engine (recommended)

Pull **real** Landsat 8 LST, ESA WorldCover land cover, GHSL morphology and
ERA5-Land meteorology for any area you draw. One-time setup:

1. Create a free account at **https://earthengine.google.com** and let it
   create/select a **Google Cloud project** (note its *project id*).
2. Authenticate once on this machine:
   ```bash
   earthengine authenticate
   ```
3. In the dashboard, set **Data source → Real satellite (Earth Engine)** and
   paste your project id. Draw an area (or pick a city) → it fetches and
   analyses the *actual* data for that area.

The fetch logic lives in [`uhi.data.gee`](src/uhi/data/gee.py) (uses
`ee.data.computePixels` to sample straight onto the analysis grid).

### Local GeoTIFFs

* **`source: geotiff`** — drop aligned GeoTIFFs into `data/rasters/`
  (`lst.tif`, `ndvi.tif`, `albedo.tif`, `built_frac.tif`, `bldg_height.tif`,
  `svf.tif`, `air_temp.tif`, `rh.tif`, `wind.tif`, `lulc.tif`). Needs `rasterio`.
  Missing `dist_water` is derived automatically from the water class.

See [`docs/methodology.md`](docs/methodology.md) for the full method,
assumptions, and the dataset → driver mapping.

---

## Project layout

```
urban-heat-ai/
├── config/config.yaml         # study area, data source, interventions
├── src/uhi/
│   ├── physics.py             # surface energy balance (shared physics)
│   ├── config.py              # config + spatial Grid + LULC scheme
│   ├── data/                  # synthetic generator + real-ready loaders
│   ├── features.py            # feature table + monotonic constraints
│   ├── hotspots.py            # heat-stress index + Getis-Ord Gi*
│   ├── model.py               # physics-informed hybrid model + drivers
│   ├── scenarios.py           # intervention simulation + optimisation
│   └── viz.py                 # map/chart helpers
├── app/dashboard.py           # Streamlit dashboard
├── scripts/
│   ├── run_pipeline.py        # end-to-end CLI
│   └── build_notebook.py      # generate the methodology notebook
├── notebooks/                 # executed methodology notebook
├── tests/                     # physics-sanity tests
└── docs/methodology.md
```
