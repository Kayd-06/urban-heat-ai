# Submission — Urban Heat Mitigation AI/ML

**Optimising Urban Heat Mitigation and cooling strategies via AI/ML, backed by
physics-informed decision making.**

A geospatial, physics-informed ML system that identifies urban heat-stress
hotspots, quantifies the drivers of urban heating, models land-surface
temperature (LST), and generates an **optimised, diversified cooling strategy**
— run on **real satellite/reanalysis data** (Google Earth Engine) for any area,
with a fully synthetic offline mode for demos.

---

## How each required outcome is delivered

| # | Required outcome | How it's delivered | Figure |
|---|---|---|---|
| 1 | **Heat-stress maps identifying hotspots** | Heat-stress index (LST + NOAA heat index) + **Getis-Ord Gi\*** clustering | `fig2_hotspots.png` |
| 2 | **Quantitative assessment of key drivers** | Permutation importance **+** physics-prior °C contributions | `fig3_drivers.png` |
| 3 | **Validated AIML model of heat dynamics** | Energy-balance prior + **monotonic** gradient-boosted residual; held-out validation | `fig4_model.png` |
| 4 | **Scenario-based evaluation of interventions** | Cool roofs, greening, street trees, water bodies → per-pixel ΔLST | `fig5_scenarios.png` |
| 5 | **Optimal strategy (type + placement + °C)** | Budget-constrained diversified optimiser | `fig6_optimisation.png` |

---

## Key results (real data — Delhi, Landsat/WorldCover/GHSL/ERA5)

- **Study area:** Delhi, 195 × 200 grid @ 100 m, Google Earth Engine
- **Hotspots:** 3,679 pixels (9.4 % of area), heat-stress threshold 37.8 °C
- **Model validation:** **R² = 0.637, RMSE = 1.47 °C, MAE = 1.11 °C**
  (a credible real-data result — real LST is genuinely noisier than synthetic)
- **Top drivers:** NDVI, distance-to-water, wind, air temperature
- **Optimal strategy** (diversified, budget 1600): 592 pixels treated,
  **mean LST reduction 8.49 °C**

  | Intervention | Placement (niche) | Pixels | Mean LST reduction |
  |---|---|---:|---:|
  | Water / blue infrastructure | built-up cores | 164 | 17.6 °C |
  | Street trees / canopy | residential streets | 200 | 7.2 °C |
  | Urban greening (parks) | bare / vacant land | 151 | 4.5 °C |
  | Cool / high-albedo roofs | high-rise rooftops | 77 | 0.2 °C |

---

## Why "physics-informed" (the core idea)

Physics enters the model two ways so interventions behave correctly:
1. **Energy-balance prior** — a surface-energy-balance model with non-negative,
   physically-signed coefficients (albedo cools, built-up warms, …).
2. **Monotonic constraints** on the ML residual — more vegetation can never
   predict a *hotter* pixel.

This is why cool roofs still show cooling even when albedo has near-zero
*statistical* importance in the data — a black-box model would wrongly dismiss
them. Water-body cooling (evaporation / thermal inertia — outside the land
driver set) is imposed directly from physics. See `docs/methodology.md`.

---

## Datasets (real mode, via Google Earth Engine)

| Driver | Source |
|---|---|
| Land surface temperature | Landsat 8 C2 L2 `ST_B10` |
| NDVI, albedo | Landsat 8 surface reflectance |
| Land use / land cover | ESA WorldCover v200 |
| Built fraction, building height | JRC GHSL (GHS_BUILT_S / _H) |
| Air temperature, humidity, wind | ERA5-Land |

---

## Reproduce

```bash
pip install -r requirements.txt          # into a venv
# real data needs a one-time: earthengine authenticate  (see README)

python scripts/run_pipeline.py            # full pipeline -> outputs/
python scripts/make_figures.py            # submission figures -> outputs/figures/
python scripts/build_notebook.py          # methodology notebook
streamlit run app/dashboard.py            # interactive dashboard
python tests/test_physics_sanity.py       # physics-sanity tests
```

Add `synthetic` to any script to run offline (no Earth Engine).

## Deliverables

- **Interactive dashboard** — `app/dashboard.py` (draw any area / preset cities)
- **Methodology notebook** — `notebooks/urban_heat_methodology.ipynb`
- **Submission figures** — `outputs/figures/fig1..fig6.png`
- **Methodology write-up** — `docs/methodology.md`
- **Source framework** — `src/uhi/`
