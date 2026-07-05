# Methodology

This document describes the method behind the framework, the assumptions it
makes, and how each problem-statement dataset maps onto a model driver.

## 1. Problem framing

Urban heat is a surface-energy-balance phenomenon. The land surface temperature
(LST) at a pixel results from the balance of net radiation against sensible,
latent and storage heat fluxes, modulated by land cover, urban morphology,
vegetation and the local atmosphere. Our goal is to (a) find where heat stress
concentrates, (b) explain it in terms of controllable drivers, and (c) choose
interventions that reduce it most, given a limited budget.

## 2. Data model (drivers)

Every pixel carries the following drivers. The synthetic generator produces
them with realistic spatial structure; the real-ready loaders read them from
satellite / reanalysis products.

| Driver | Units | Real source (problem statement) |
|---|---|---|
| `lst` | °C | Landsat 8 ST_B10 / ECOSTRESS |
| `lulc` | class | Sentinel-2 / Landsat classification |
| `ndvi` | – | Sentinel-2 (B8−B4)/(B8+B4) |
| `albedo` | – | Landsat narrow→broadband albedo |
| `built_frac` | 0–1 | GHSL built-up / impervious fraction |
| `bldg_height` | m | UT-GLOBUS / OSM building heights |
| `svf` | 0–1 | Derived from morphology (canyon geometry) |
| `dist_water` | m | Distance transform of water class |
| `air_temp` | °C | ERA5-Land / CPCB |
| `rh` | % | ERA5-Land / CPCB |
| `wind` | m/s | ERA5-Land |
| `solar` | index | Insolation (clear-sky / ERA5) |

LULC classes: `0 water · 1 vegetation · 2 built_low · 3 built_high · 4 bare`.

## 3. Heat-stress index & hotspots

Surface temperature alone under-represents human heat stress, which also depends
on humidity. We therefore combine:

* the **satellite LST** (radiant surface load), and
* the **NOAA heat index** computed from air temperature and relative humidity
  (Rothfusz regression, with the standard low-temperature fallback),

into a convex **heat-stress index** `HSI = w·LST + (1−w)·HeatIndex` (default
`w = 0.6`).

A pixel is flagged a **hotspot** only if it is both:

1. **above the p-th percentile** of HSI (default p = 90), *and*
2. part of a **statistically significant hot cluster** via the **Getis-Ord
   Gi\*** local statistic (default z ≥ 1.96), computed with a square
   neighbourhood.

Requiring both conditions removes isolated warm pixels and produces contiguous,
actionable hotspots.

## 4. Physics-informed LST model

We decompose LST into a physical prior plus a learned residual:

```
LST(x) = f_phys(x)  +  g_ML(x)
```

### 4.1 Energy-balance prior `f_phys`

A linearised surface energy balance (`uhi/physics.py`) expresses LST as a sum of
additive physical terms, each with a **fixed physical sign**:

| Term | Expression | Effect |
|---|---|---|
| absorbed shortwave | `(1 − albedo)·solar` | + warming |
| evapotranspiration | `ndvi` | − cooling |
| water proximity | `exp(−dist_water/L)` | − cooling |
| built fraction | `built_frac` | + warming |
| storage mass | `bldg_height/H₀` | + warming |
| canyon trapping | `1 − svf` | + warming |
| ventilation | `wind` | − cooling |
| advection | `air_temp` | + warming |

The prior is fit with **non-negative least squares** on sign-adjusted terms, so
the recovered coefficients can only reinforce the physically-correct direction.

### 4.2 Monotonic residual `g_ML`

A `HistGradientBoostingRegressor` learns the residual `LST − f_phys` — the
nonlinear interactions and saturation effects the linear prior cannot capture
(e.g. dense canyons trapping *extra* heat). It is constrained to be
**monotonic** in each driver's physical direction (`features.MONOTONIC_CST`).

### 4.3 Why this matters for interventions

Because both stages are monotonic in the drivers, a cooling intervention can
**never** produce an unphysical warming response. Crucially, the physics prior
retains a real coefficient for drivers that barely vary in the training scene
(e.g. albedo), so **cool-roof interventions still cool** even though a black-box
model would rank albedo as unimportant. This is the core value of the
physics-informed approach and is demonstrated quantitatively in the notebook.

### 4.4 Validation

The model is validated on a held-out pixel split (default 25%), reporting R²,
RMSE and MAE, plus a predicted-vs-observed plot. On the default synthetic Delhi
scene it reaches R² ≈ 0.99, RMSE ≈ 0.7 °C.

## 5. Driver analysis

Two complementary rankings:

* **Permutation importance** (data-driven): drop in held-out R² when a driver is
  shuffled — "how much does the *observed variation* in this driver explain?"
* **Physics-prior contribution** (causal): the standardised °C contribution of
  each energy-balance term — "how strong is the *physical lever*?"

Reading them together separates *what varies here* from *what we can act on*.

## 6. Cooling scenarios & optimisation

### 6.1 Simulation

Each intervention edits driver rasters; the trained model re-predicts LST and we
report ΔLST = LST_after − LST_before (negative = cooling):

| Intervention | Driver edit |
|---|---|
| Cool / high-albedo roofs | `albedo += Δ` |
| Urban greening | `ndvi ↑` (parks / grass) |
| Street trees / canopy | `ndvi ↑↑` (ET + shade) |
| Water body | convert to water; **recompute `dist_water`** so neighbourhood cooling propagates, and set the new water surface near local air temperature (see below) |

Each intervention has a distinct **niche** — the land type it naturally suits
(cool roofs on high-rise rooftops, street trees in residential streets, greening
on bare/vacant land, water/blue infrastructure in built-up areas) — so the
strategy places the right measure in the right place.

**Water-surface temperature.** A new water body's temperature is governed by
evaporation and thermal inertia, not by the land drivers the model was trained
on (indeed, water's low albedo would make the *land* model predict it *warmer*).
We therefore impose it directly: a converted water pixel settles a few degrees
below local air temperature. This matches thermal imagery, where open water is
typically 10–15 °C cooler than sunlit built surfaces at midday.

### 6.2 Budget-constrained optimisation

Given a total budget in cost units and a per-intervention unit cost, two
strategies are available (`optimization.strategy`):

* **`greedy`** — the pure cost-effectiveness optimum. Rank all
  (pixel, intervention) candidates by cooling ÷ cost and allocate greedily
  (each pixel gets at most one intervention) until the budget is spent. This is
  the classic greedy heuristic for a budgeted maximum-coverage problem: fast,
  transparent, near-optimal when marginal effects are local.

* **`portfolio`** (default) — a *diversified* strategy. Reserve an equal budget
  share for each intervention and fill the highest-benefit pixels in its own
  niche first, then spend any leftover on the global cost-effectiveness optimum.
  This mirrors how a real cooling programme funds a *mix* of measures (some cool
  roofs, some trees, some greening, some blue infrastructure) rather than
  putting the whole budget into the single most cost-effective one — which, on a
  built-up hotspot zone, would otherwise be dominated by one measure.

Both return the same deliverable (§6.3). The greedy result answers "what is the
single most cost-effective allocation?"; the portfolio result answers "what is a
balanced, deployable programme across intervention types?".

### 6.3 Deliverable

The optimiser returns the **optimal intervention strategy**: an assignment map
(*type* of intervention × *spatial placement*) and the achieved **ΔLST (°C)** per
pixel, plus a per-intervention summary (pixels, cost, mean cooling).

## 7. Limitations & extensions

* Synthetic LST encodes a *chosen* physics; on real data, retrain and re-validate
  against held-out Landsat/ECOSTRESS scenes and, ideally, in-situ CPCB stations.
* SVF and building height should come from real 3-D morphology (UT-GLOBUS/OSM);
  the microclimate detail of tools like **SOLWEIG** can replace the linear
  canyon term for street-level accuracy.
* The greedy optimiser can be swapped for an ILP / submodular solver if exact
  budget optimality is required.
* Add temporal dynamics (diurnal / seasonal ECOSTRESS overpasses) for
  time-resolved heat-stress and intervention persistence.
