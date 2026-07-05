"""Build (and execute) the methodology notebook with embedded outputs.

    python scripts/build_notebook.py

Writes notebooks/urban_heat_methodology.ipynb with narrative + code +
rendered figures, so it doubles as the written methodology report.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def md(text):
    return nbf.v4.new_markdown_cell(text.strip("\n"))


def code(src):
    return nbf.v4.new_code_cell(src.strip("\n"))


CELLS = [
    md(r"""
# Urban Heat Mitigation & Cooling Strategy — AI/ML + Physics

**A geospatial, physics-informed machine-learning framework** to (1) map urban
heat-stress hotspots, (2) quantify the drivers of urban heating, (3) model
land-surface-temperature (LST) dynamics, and (4) generate an **optimised,
scenario-based cooling strategy**.

This notebook is the methodology walkthrough. It runs on **real satellite &
reanalysis data** pulled live from **Google Earth Engine** (Landsat 8, ESA
WorldCover, JRC GHSL, ERA5-Land). Setting `data.source = "synthetic"` swaps in
a procedural scene with the identical downstream code — useful for offline demos.

**Pipeline**

| Stage | What it does | Key module |
|---|---|---|
| Data | Build gridded drivers (LST, LULC, NDVI, albedo, morphology, meteorology) | `uhi.data` |
| Hotspots | Heat-stress index + Getis-Ord Gi* clustering | `uhi.hotspots` |
| Model | Energy-balance prior + monotonic gradient-boosted residual | `uhi.model` |
| Drivers | Permutation importance + physical contributions | `uhi.model` |
| Scenarios | Simulate & spatially optimise interventions | `uhi.scenarios` |
"""),
    code(r"""
from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path.cwd().parent           # notebook runs from notebooks/
sys.path.insert(0, str(ROOT / "src"))

from uhi.config import load_config, Grid
from uhi.data import load_scene
from uhi.hotspots import detect_hotspots
from uhi.model import train_model
from uhi.scenarios import simulate_intervention, optimize_interventions
from uhi import viz

cfg = load_config(ROOT / "config" / "config.yaml")
cfg["data"]["source"] = "gee"      # use REAL Earth Engine data (set "synthetic" for offline)
grid = Grid.from_config(cfg)
print(f"Study area: {grid.city}  |  grid {grid.nrows}x{grid.ncols} @ {grid.resolution_m:.0f} m")
print(f"Data source: {cfg['data']['source']}  |  GEE project: {cfg['data']['gee']['project']}")
"""),
    md(r"""
## 1 · Study area & input drivers

We build a regular analysis grid over the AOI and assemble the driver stack.
Each driver corresponds to a real dataset from the problem statement:

* **LST** ← Landsat 8 / ECOSTRESS thermal
* **LULC / NDVI / albedo** ← Sentinel-2 / Landsat
* **built fraction, building height, sky-view-factor** ← GHSL / OSM / UT-GLOBUS morphology
* **air temperature, humidity, wind** ← ERA5 / CPCB

Here they are fetched **live from Earth Engine** for the AOI: Landsat 8 gives a
cloud-masked LST composite plus NDVI and broadband albedo; ESA WorldCover gives
land cover; JRC GHSL gives built fraction and building height; ERA5-Land gives
air temperature, humidity and wind. Everything is resampled onto the analysis
grid (the fetch takes a few seconds).
"""),
    code(r"""
scene = load_scene(cfg, grid)   # <- live Earth Engine fetch

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
viz.plot_lulc(scene, ax=ax[0])
viz.plot_raster(scene["lst"], grid, "Land surface temperature", ax=ax[1])
viz.plot_raster(scene["ndvi"], grid, "NDVI", cmap="YlGn", ax=ax[2], label="NDVI")
plt.tight_layout(); plt.show()
"""),
    md(r"""
## 2 · Heat-stress index & hotspot detection

Human heat stress is more than surface temperature, so we combine the satellite
**LST** with the meteorological **NOAA heat index** (air temperature + humidity)
into a composite *heat-stress index* (HSI, °C).

A pixel is a **hotspot** only if it is both (a) above the configured HSI
percentile **and** (b) part of a statistically-significant hot cluster — the
**Getis-Ord Gi\*** local statistic (z ≥ 1.96). This removes isolated warm
pixels and yields contiguous, actionable hotspots.
"""),
    code(r"""
hot = detect_hotspots(scene, cfg)
print(f"Hotspot pixels: {int(hot['hotspot_mask'].sum())} "
      f"({100*hot['hotspot_mask'].mean():.1f}% of area)  |  "
      f"HSI threshold = {hot['threshold']:.1f} °C")

fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
viz.plot_raster(hot["hsi"], grid, "Heat-stress index (HSI)", ax=ax[0])
viz.plot_raster(hot["gi_z"], grid, "Getis-Ord Gi* z-score", cmap="RdBu_r", ax=ax[1], label="z")
viz.plot_hotspots(scene, hot, ax=ax[2])
plt.tight_layout(); plt.show()
"""),
    md(r"""
## 3 · Physics-informed LST model

We model LST as:

$$\text{LST} = \underbrace{f_\text{phys}(\mathbf{x})}_{\text{energy-balance prior}}
              + \underbrace{g_\text{ML}(\mathbf{x})}_{\text{monotonic residual}}$$

* **Energy-balance prior** — a linear model on physical terms (absorbed
  shortwave, evapotranspiration, water proximity, built fraction, thermal mass,
  canyon trapping, ventilation, advection) fit with **non-negative coefficients**
  so every term keeps its physically-correct sign.
* **Monotonic residual** — a gradient-boosted tree model learns the nonlinear
  residual, **constrained to be monotonic** in each driver's physical direction.

Because both stages are monotonic in the drivers, a cooling intervention can
never produce an unphysical *warming* — which is what makes the scenario engine
in §5 trustworthy.

> On **real** Earth Engine data, expect a lower R² than the synthetic case:
> real LST carries genuine noise and drivers we don't observe. An R² in the
> ~0.6–0.75 range with RMSE ≈ 1.5 °C at 100 m is a solid, credible result — a
> near-perfect fit on real data would actually be suspicious.
"""),
    code(r"""
tm = train_model(scene, cfg)
print("Validation:  R2 = {r2:.3f}   RMSE = {rmse:.2f} °C   MAE = {mae:.2f} °C"
      .format(**tm.metrics))

# predicted-vs-observed on a held-out sample
from uhi.features import scene_to_frame, FEATURE_COLS
frame = scene_to_frame(scene).sample(min(4000, grid.nrows*grid.ncols), random_state=0)
pred = tm.model.predict(frame[FEATURE_COLS].to_numpy(float))
obs = frame["lst"].to_numpy(float)
fig, ax = plt.subplots(figsize=(5, 5))
ax.scatter(obs, pred, s=4, alpha=0.3, color="#d7301f")
lims = [min(obs.min(), pred.min()), max(obs.max(), pred.max())]
ax.plot(lims, lims, "k--", lw=1)
ax.set_xlabel("Observed LST (°C)"); ax.set_ylabel("Predicted LST (°C)")
ax.set_title("Predicted vs observed"); plt.tight_layout(); plt.show()
"""),
    md(r"""
## 4 · What drives urban heating here?

Two complementary views:

* **Permutation importance** (data-driven) — how much held-out R² drops when a
  driver is shuffled.
* **Physics-prior contribution** (causal) — the standardised °C contribution of
  each energy-balance term.

Note how a driver can have *low statistical importance yet a real physical
effect*: e.g. albedo barely varies across the scene (low permutation
importance), but the physics prior still assigns it a genuine cooling
coefficient — which is exactly why cool-roof interventions work in §5. A purely
data-driven model would wrongly dismiss them.
"""),
    code(r"""
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
viz.plot_importance(tm.importance, ax=ax[0], title="ML permutation importance")
names = list(tm.prior_contrib.keys())[::-1]
ax[1].barh(names, [tm.prior_contrib[n] for n in names], color="#2c7fb8")
ax[1].set_title("Physics-prior contribution (°C, standardised)")
plt.tight_layout(); plt.show()

print("Top drivers:", ", ".join(list(tm.importance)[:4]))
"""),
    md(r"""
## 5 · Cooling scenarios & spatial optimisation

Each intervention edits the driver rasters and the trained model re-predicts
LST, giving a per-pixel cooling ΔLST:

* **Cool / high-albedo roofs** — raise albedo
* **Urban greening** — raise NDVI (parks / grass)
* **Street trees / canopy** — high NDVI (ET + shade)
* **Water body** — convert to water; distance-to-water is recomputed so
  neighbourhood cooling propagates

First, a single-intervention response map:
"""),
    code(r"""
sim = simulate_intervention(scene, tm.model, "cool_roofs", cfg,
                            where=hot["hotspot_mask"].ravel())
viz.plot_raster(sim["delta"], grid, "ΔLST — cool roofs on hotspots",
                cmap="RdBu", label="Δ°C")
plt.tight_layout(); plt.show()
print(f"Mean cooling where applied: {sim['delta'][sim['delta']<0].mean():.2f} °C")
"""),
    md(r"""
### Optimised strategy under a budget

Finally we **greedily allocate a limited budget** across all intervention types
and locations, always taking the highest **cooling-per-cost** action next, and
treating only hotspot pixels. The output is the deliverable: *which* intervention
goes *where*, and the *estimated °C reduction*.
"""),
    code(r"""
opt = optimize_interventions(scene, tm.model, hot, cfg)
s = opt["summary"]
print(f"Budget spent: {s['spent']:.0f}/{s['budget']:.0f}  |  "
      f"pixels treated: {s['n_treated']}  |  "
      f"mean cooling (treated): {s['mean_cooling_treated']:.2f} °C\n")
for name, v in s["per_intervention"].items():
    print(f"  {v['label']:28s}  {v['pixels']:4d} px   "
          f"mean ΔLST {v['mean_cooling_degC']:.2f} °C")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
viz.plot_intervention_map(scene, opt, cfg, ax=ax[0])
viz.plot_raster(opt["delta_T"], grid, "Achieved cooling ΔLST",
                cmap="RdBu", ax=ax[1], label="Δ°C")
plt.tight_layout(); plt.show()
"""),
    md(r"""
## 6 · Data sources & reproducibility

Everything above ran on **real Earth Engine data**. Switching data source is a
one-line change in the setup cell (or `config.yaml`):

```python
cfg["data"]["source"] = "gee"        # real satellite/reanalysis (used here)
cfg["data"]["source"] = "synthetic"  # offline procedural scene
cfg["data"]["source"] = "geotiff"    # your own aligned rasters in data/rasters/
```

Because every loader returns the **same scene schema** (same keys, same units),
hotspots, model, drivers and optimisation run unchanged across all three. Real
datasets used here: Landsat 8 `ST_B10` (LST), Landsat SR (NDVI, albedo), ESA
WorldCover (land cover), JRC GHSL (built fraction, building height), ERA5-Land
(air temperature, humidity, wind) — see `uhi.data.gee`.

**Outcomes produced:** heat-stress maps & hotspots · quantified drivers ·
validated physics-informed LST model · scenario evaluation · optimal
intervention strategy (type + placement + estimated °C reduction).
"""),
]


def main():
    nb = nbf.v4.new_notebook()
    nb.cells = CELLS
    nb.metadata["kernelspec"] = {
        "name": "uhi-venv", "display_name": "UHI (venv)", "language": "python"}
    NB_DIR.mkdir(exist_ok=True)
    print("Executing notebook (this runs the full pipeline)…")
    client = NotebookClient(nb, timeout=600, kernel_name="uhi-venv",
                            resources={"metadata": {"path": str(NB_DIR)}})
    client.execute()
    out = NB_DIR / "urban_heat_methodology.ipynb"
    nbf.write(nb, out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
