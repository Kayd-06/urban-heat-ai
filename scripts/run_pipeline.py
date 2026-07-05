"""Run the full urban-heat pipeline end to end and write outputs.

    python scripts/run_pipeline.py              # real Earth Engine data (default)
    python scripts/run_pipeline.py synthetic    # offline procedural scene
    python scripts/run_pipeline.py gee config/config.yaml

Produces, under `outputs/`:
  * figures: lulc, lst, hotspots, driver importance, optimised interventions
  * report.json: metrics, driver ranking, optimisation summary
  * scene.npz: rasters for reuse (dashboard / notebooks)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# make `import uhi` work when run from the repo root
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uhi import viz  # noqa: E402
from uhi.config import Grid, load_config  # noqa: E402
from uhi.data import load_scene  # noqa: E402
from uhi.hotspots import detect_hotspots  # noqa: E402
from uhi.model import train_model  # noqa: E402
from uhi.scenarios import optimize_interventions  # noqa: E402


def main(source: str = "gee", config_path: str | None = None) -> None:
    cfg = load_config(config_path or "config/config.yaml")
    cfg["data"]["source"] = source
    out = ROOT / cfg["project"]["out_dir"]
    out.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Building scene for {cfg['aoi']['city']} "
          f"(source={cfg['data']['source']}) ...")
    grid = Grid.from_config(cfg)
    try:
        scene = load_scene(cfg, grid)
    except Exception as e:
        if source == "gee":
            print("\n[!] Could not load real Earth Engine data:\n"
                  f"    {e}\n"
                  "    Run offline instead:  python scripts/run_pipeline.py synthetic")
            sys.exit(1)
        raise
    print(f"      grid = {grid.nrows} x {grid.ncols} @ {grid.resolution_m} m")

    print("[2/5] Detecting heat-stress hotspots ...")
    hot = detect_hotspots(scene, cfg)
    n_hot = int(hot["hotspot_mask"].sum())
    print(f"      {n_hot} hotspot pixels "
          f"({100 * n_hot / scene['lst'].size:.1f}% of area)")

    print("[3/5] Training physics-informed LST model ...")
    tm = train_model(scene, cfg)
    print(f"      R2={tm.metrics['r2']:.3f}  RMSE={tm.metrics['rmse']:.2f}°C  "
          f"MAE={tm.metrics['mae']:.2f}°C")
    top = list(tm.importance.items())[:3]
    print("      top drivers: " + ", ".join(f"{k} ({v:.2f})" for k, v in top))

    print("[4/5] Optimising cooling interventions ...")
    opt = optimize_interventions(scene, tm.model, hot, cfg)
    s = opt["summary"]
    print(f"      treated {s['n_treated']} px, spent {s['spent']:.0f}/"
          f"{s['budget']:.0f} budget, mean cooling "
          f"{s['mean_cooling_treated']:.2f}°C")

    print("[5/5] Writing figures & report ...")
    _save_figures(scene, hot, tm, opt, cfg, out)

    report = {
        "city": grid.city,
        "grid": {"nrows": grid.nrows, "ncols": grid.ncols,
                 "resolution_m": grid.resolution_m},
        "hotspots": {"n_pixels": n_hot, "threshold_degC": hot["threshold"]},
        "model_metrics": tm.metrics,
        "driver_importance": tm.importance,
        "physics_prior_contribution": tm.prior_contrib,
        "optimisation": s,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))

    np.savez_compressed(
        out / "scene.npz",
        lulc=scene["lulc"], lst=scene["lst"],
        hsi=hot["hsi"], hotspot_mask=hot["hotspot_mask"],
        assignment=opt["assignment"], delta_T=opt["delta_T"],
        bbox=np.array(grid.bbox),
    )
    print(f"\nDone. Outputs in: {out}")


def _save_figures(scene, hot, tm, opt, cfg, out):
    viz.plot_lulc(scene); plt.tight_layout()
    plt.savefig(out / "01_lulc.png", dpi=130); plt.close()

    viz.plot_raster(scene["lst"], scene["grid"], "Land surface temperature",
                    cmap="inferno")
    plt.tight_layout(); plt.savefig(out / "02_lst.png", dpi=130); plt.close()

    viz.plot_hotspots(scene, hot); plt.tight_layout()
    plt.savefig(out / "03_hotspots.png", dpi=130); plt.close()

    viz.plot_importance(tm.importance); plt.tight_layout()
    plt.savefig(out / "04_drivers.png", dpi=130); plt.close()

    viz.plot_intervention_map(scene, opt, cfg); plt.tight_layout()
    plt.savefig(out / "05_interventions.png", dpi=130); plt.close()


if __name__ == "__main__":
    # Usage: python scripts/run_pipeline.py [gee|synthetic|geotiff] [config.yaml]
    args = [a for a in sys.argv[1:]]
    src = "gee"
    cfg_path = None
    for a in args:
        if a in ("gee", "synthetic", "geotiff"):
            src = a
        else:
            cfg_path = a
    main(source=src, config_path=cfg_path)
