"""Generate publication-quality figures for the submission.

    python scripts/make_figures.py            # real Earth Engine data (default)
    python scripts/make_figures.py synthetic  # offline

Writes high-resolution PNGs to `outputs/figures/`, one figure per required
outcome of the problem statement:

  fig1_study_area.png     input drivers (LULC, LST, NDVI, albedo, built, height)
  fig2_hotspots.png       heat-stress index, Getis-Ord Gi*, detected hotspots
  fig3_drivers.png        ML importance + physics-prior contributions
  fig4_model.png          predicted-vs-observed validation + residual map
  fig5_scenarios.png      per-intervention cooling (ΔLST) maps
  fig6_optimisation.png   optimal strategy: placement, cooling, per-type summary
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uhi.config import (LULC_COLORS, LULC_NAMES, Grid,  # noqa: E402
                        load_config)
from uhi.data import load_scene  # noqa: E402
from uhi.features import FEATURE_COLS, scene_to_frame  # noqa: E402
from uhi.hotspots import detect_hotspots  # noqa: E402
from uhi.model import train_model  # noqa: E402
from uhi.scenarios import optimize_interventions, simulate_intervention  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

# ---- consistent, submission-friendly styling ----------------------------
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})
DIVERGING = "RdBu_r"


def _extent(grid):
    lo0, la0, lo1, la1 = grid.bbox
    return [lo0, lo1, la0, la1]


def _geo(ax, grid):
    ax.set_xlabel("lon", fontsize=8)
    ax.set_ylabel("lat", fontsize=8)
    ax.tick_params(labelsize=7)


def _img(ax, arr, grid, title, cmap="inferno", label="", vmin=None, vmax=None,
         center=None):
    if center is not None:
        m = np.nanmax(np.abs(arr - center))
        vmin, vmax = center - m, center + m
    im = ax.imshow(arr, cmap=cmap, extent=_extent(grid), vmin=vmin, vmax=vmax)
    ax.set_title(title)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.ax.tick_params(labelsize=7)
    if label:
        cb.set_label(label, fontsize=8)
    _geo(ax, grid)
    return im


def _footer(fig, scene):
    src = scene["meta"].get("source", "?")
    tag = "real satellite/reanalysis (Google Earth Engine)" if src == "gee" \
        else f"{src} data"
    fig.text(0.5, 0.005,
             f"Urban Heat Mitigation AI/ML  ·  {scene['grid'].city}  ·  "
             f"{tag}  ·  grid {scene['grid'].nrows}×{scene['grid'].ncols} "
             f"@ {scene['grid'].resolution_m:.0f} m",
             ha="center", fontsize=7.5, color="#555")


# -------------------------------------------------------------------------
def fig_study_area(scene, out):
    grid = scene["grid"]
    fig, ax = plt.subplots(2, 3, figsize=(14, 8.5))

    codes = sorted(LULC_NAMES)
    cmap = ListedColormap([LULC_COLORS[c] for c in codes])
    norm = BoundaryNorm([c - 0.5 for c in codes] + [codes[-1] + 0.5], cmap.N)
    ax[0, 0].imshow(scene["lulc"], cmap=cmap, norm=norm, extent=_extent(grid))
    ax[0, 0].set_title("Land use / land cover")
    handles = [plt.Rectangle((0, 0), 1, 1, color=LULC_COLORS[c]) for c in codes]
    ax[0, 0].legend(handles, [LULC_NAMES[c] for c in codes],
                    loc="lower right", fontsize=6.5, framealpha=0.9)
    _geo(ax[0, 0], grid)

    _img(ax[0, 1], scene["lst"], grid, "Land surface temperature", "inferno", "°C")
    _img(ax[0, 2], scene["ndvi"], grid, "NDVI (vegetation)", "YlGn", "NDVI")
    _img(ax[1, 0], scene["albedo"], grid, "Albedo", "cividis", "")
    _img(ax[1, 1], scene["built_frac"], grid, "Built fraction", "OrRd", "frac")
    _img(ax[1, 2], scene["bldg_height"], grid, "Building height", "magma", "m")

    fig.suptitle(f"{grid.city} — urban-climate drivers", fontsize=14, y=0.98)
    _footer(fig, scene)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(out / "fig1_study_area.png"); plt.close(fig)


def fig_hotspots(scene, hot, out):
    grid = scene["grid"]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    _img(ax[0], hot["hsi"], grid, "Heat-stress index (LST + heat index)",
         "inferno", "°C")
    _img(ax[1], hot["gi_z"], grid, "Getis-Ord Gi* (hot-cluster z-score)",
         DIVERGING, "z", center=0.0)
    ax[2].imshow(scene["lst"], cmap="Greys_r", extent=_extent(grid), alpha=0.6)
    ax[2].imshow(np.ma.masked_where(~hot["hotspot_mask"], hot["hotspot_mask"]),
                 cmap=ListedColormap(["#d7191c"]), extent=_extent(grid))
    n = int(hot["hotspot_mask"].sum())
    ax[2].set_title(f"Detected hotspots  ({n} px, "
                    f"{100*hot['hotspot_mask'].mean():.1f}% of area)")
    _geo(ax[2], grid)
    fig.suptitle(f"{grid.city} — heat-stress hotspots", fontsize=14, y=1.0)
    _footer(fig, scene)
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    fig.savefig(out / "fig2_hotspots.png"); plt.close(fig)


def fig_drivers(scene, tm, out):
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    names = list(tm.importance.keys())[::-1]
    ax[0].barh(names, [tm.importance[n] for n in names], color="#d7301f")
    ax[0].set_title("ML permutation importance")
    ax[0].set_xlabel("drop in held-out R² when shuffled")

    pn = list(tm.prior_contrib.keys())[::-1]
    ax[1].barh(pn, [tm.prior_contrib[n] for n in pn], color="#2c7fb8")
    ax[1].set_title("Physics-prior contribution")
    ax[1].set_xlabel("standardised °C contribution")

    fig.suptitle(f"{scene['grid'].city} — drivers of urban heating",
                 fontsize=14, y=1.0)
    _footer(fig, scene)
    fig.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(out / "fig3_drivers.png"); plt.close(fig)


def fig_model(scene, tm, out):
    grid = scene["grid"]
    frame = scene_to_frame(scene)
    pred_all = tm.model.predict(frame[FEATURE_COLS].to_numpy(float))
    obs_all = frame["lst"].to_numpy(float)
    resid = (obs_all - pred_all).reshape(grid.shape)

    samp = np.random.default_rng(0).choice(len(obs_all),
                                           size=min(6000, len(obs_all)),
                                           replace=False)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    ax[0].scatter(obs_all[samp], pred_all[samp], s=5, alpha=0.25, color="#d7301f")
    lims = [min(obs_all.min(), pred_all.min()), max(obs_all.max(), pred_all.max())]
    ax[0].plot(lims, lims, "k--", lw=1)
    ax[0].set_xlabel("Observed LST (°C)")
    ax[0].set_ylabel("Predicted LST (°C)")
    ax[0].set_title("Predicted vs observed (held-out)")
    m = tm.metrics
    ax[0].text(0.05, 0.95,
               f"R² = {m['r2']:.3f}\nRMSE = {m['rmse']:.2f} °C\nMAE = {m['mae']:.2f} °C",
               transform=ax[0].transAxes, va="top", fontsize=10,
               bbox=dict(boxstyle="round", fc="white", ec="#ccc"))
    _img(ax[1], resid, grid, "Residual (observed − predicted)", DIVERGING,
         "°C", center=0.0)
    fig.suptitle(f"{grid.city} — physics-informed LST model validation",
                 fontsize=14, y=1.0)
    _footer(fig, scene)
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    fig.savefig(out / "fig4_model.png"); plt.close(fig)


def fig_scenarios(scene, tm, cfg, hot, out):
    grid = scene["grid"]
    names = list(cfg["interventions"].keys())
    fig, ax = plt.subplots(2, 2, figsize=(12.5, 9))
    for a, name in zip(ax.ravel(), names):
        sim = simulate_intervention(scene, tm.model, name, cfg,
                                    where=hot["hotspot_mask"].ravel())
        d = sim["delta"]
        cooled = d[(d < 0)]
        mean_c = cooled.mean() if cooled.size else 0.0
        _img(a, d, grid,
             f"{cfg['interventions'][name]['label']}\n(mean ΔLST {mean_c:.2f} °C)",
             DIVERGING, "Δ°C", center=0.0)
    fig.suptitle(f"{grid.city} — cooling intervention scenarios (ΔLST on hotspots)",
                 fontsize=14, y=1.0)
    _footer(fig, scene)
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    fig.savefig(out / "fig5_scenarios.png"); plt.close(fig)


def fig_optimisation(scene, opt, cfg, hot, out):
    grid = scene["grid"]
    s = opt["summary"]
    names = opt["names"]
    fig = plt.figure(figsize=(15, 5))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1])

    # (a) assignment map
    ax0 = fig.add_subplot(gs[0])
    palette = ["#00000000", "#4575b4", "#91cf60", "#1a9850", "#7b3294"]
    ax0.imshow(scene["lst"], cmap="Greys_r", extent=_extent(grid), alpha=0.55)
    cmap = ListedColormap(palette[: len(names) + 1])
    norm = BoundaryNorm(np.arange(-0.5, len(names) + 1), cmap.N)
    ax0.imshow(np.ma.masked_where(opt["assignment"] == 0, opt["assignment"]),
               cmap=cmap, norm=norm, extent=_extent(grid))
    handles = [plt.Rectangle((0, 0), 1, 1, color=palette[k])
               for k in range(1, len(names) + 1)]
    ax0.legend(handles, [cfg["interventions"][n]["label"] for n in names],
               loc="lower right", fontsize=6.5, framealpha=0.9)
    ax0.set_title("Optimal intervention placement")
    _geo(ax0, grid)

    # (b) achieved cooling
    ax1 = fig.add_subplot(gs[1])
    _img(ax1, opt["delta_T"], grid, "Achieved cooling (ΔLST)", DIVERGING,
         "Δ°C", center=0.0)

    # (c) per-intervention summary bars
    ax2 = fig.add_subplot(gs[2])
    labels = [cfg["interventions"][n]["label"] for n in names]
    pix = [s["per_intervention"][n]["pixels"] for n in names]
    cool = [s["per_intervention"][n]["mean_cooling_degC"] for n in names]
    y = np.arange(len(names))
    ax2.barh(y, cool, color="#2c7fb8")
    ax2.set_yticks(y); ax2.set_yticklabels(labels, fontsize=8)
    ax2.set_xlabel("mean LST reduction per pixel (°C)")
    ax2.set_title("Effectiveness by intervention")
    for i, (c, p) in enumerate(zip(cool, pix)):
        ax2.text(c + 0.05, i, f"{p} px", va="center", fontsize=7.5)

    fig.suptitle(
        f"{grid.city} — optimal cooling strategy   |   budget "
        f"{s['spent']:.0f}/{s['budget']:.0f}   |   {s['n_treated']} px treated"
        f"   |   mean LST reduction {abs(s['mean_cooling_treated']):.2f} °C",
        fontsize=12.5, y=0.99)
    _footer(fig, scene)
    fig.tight_layout(rect=[0, 0.04, 1, 0.90])
    fig.savefig(out / "fig6_optimisation.png"); plt.close(fig)


def main(source="gee"):
    cfg = load_config(ROOT / "config" / "config.yaml")
    cfg["data"]["source"] = source
    out = ROOT / "outputs" / "figures"
    out.mkdir(parents=True, exist_ok=True)

    print(f"Loading scene ({source}) ...")
    grid = Grid.from_config(cfg)
    try:
        scene = load_scene(cfg, grid)
    except Exception as e:
        if source == "gee":
            print(f"[!] Earth Engine load failed: {e}\n"
                  "    Try: python scripts/make_figures.py synthetic")
            sys.exit(1)
        raise
    print("Detecting hotspots, training model, optimising ...")
    hot = detect_hotspots(scene, cfg)
    tm = train_model(scene, cfg)
    opt = optimize_interventions(scene, tm.model, hot, cfg)

    print("Rendering figures ...")
    fig_study_area(scene, out)
    fig_hotspots(scene, hot, out)
    fig_drivers(scene, tm, out)
    fig_model(scene, tm, out)
    fig_scenarios(scene, tm, cfg, hot, out)
    fig_optimisation(scene, opt, cfg, hot, out)
    print(f"\nDone. 6 figures written to: {out}")


if __name__ == "__main__":
    src = "gee"
    for a in sys.argv[1:]:
        if a in ("gee", "synthetic", "geotiff"):
            src = a
    main(src)
