"""Physics-sanity checks. Run with pytest, or directly:

    python tests/test_physics_sanity.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uhi.config import Grid, load_config
from uhi.data import load_scene
from uhi.hotspots import detect_hotspots
from uhi.model import train_model
from uhi.scenarios import simulate_intervention


def _setup():
    cfg = load_config(ROOT / "config" / "config.yaml")
    cfg["data"]["source"] = "synthetic"    # keep tests offline & deterministic
    cfg["aoi"]["max_pixels"] = 90          # small + fast for tests
    grid = Grid.from_config(cfg)
    scene = load_scene(cfg, grid)
    return cfg, grid, scene


def test_model_accuracy():
    cfg, grid, scene = _setup()
    tm = train_model(scene, cfg)
    assert tm.metrics["r2"] > 0.9, tm.metrics
    assert tm.metrics["rmse"] < 2.0, tm.metrics


def test_interventions_cool():
    """Every intervention must, on average, cool the pixels it edits."""
    cfg, grid, scene = _setup()
    tm = train_model(scene, cfg)
    for name in cfg["interventions"]:
        sim = simulate_intervention(scene, tm.model, name, cfg)
        edited = sim["delta"][sim["eligible"]]
        assert edited.mean() <= 1e-6, f"{name} warmed on average: {edited.mean():.3f}"


def test_cool_roofs_effective_despite_low_importance():
    """Physics prior keeps cool roofs effective even if albedo importance is low."""
    cfg, grid, scene = _setup()
    tm = train_model(scene, cfg)
    sim = simulate_intervention(scene, tm.model, "cool_roofs", cfg)
    cooled = sim["delta"][sim["eligible"]]
    assert cooled.mean() < -0.2, f"cool roofs too weak: {cooled.mean():.3f}"


def test_hotspots_reasonable():
    cfg, grid, scene = _setup()
    hot = detect_hotspots(scene, cfg)
    frac = float(hot["hotspot_mask"].mean())
    assert 0.0 < frac < 0.25, frac


if __name__ == "__main__":
    fns = [test_model_accuracy, test_interventions_cool,
           test_cool_roofs_effective_despite_low_importance,
           test_hotspots_reasonable]
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
    print("\nAll physics-sanity checks passed.")
