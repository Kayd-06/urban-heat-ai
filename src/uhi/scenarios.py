"""Cooling-intervention simulation and spatial optimisation.

Given the trained physics-informed model, we can ask counterfactual
questions: *if* we raise albedo (cool roofs), add vegetation (greening /
tree canopy) or introduce water at a set of pixels, how much does predicted
LST fall?

Two capabilities:
  * `simulate_intervention` — apply one intervention to all eligible pixels
    and return the per-pixel cooling (deltaT) map.
  * `optimize_interventions` — greedily allocate a limited budget across
    intervention types and locations to maximise total cooling of the
    detected hotspots (highest cooling-per-cost first).

Interventions edit driver rasters; introducing water also recomputes the
distance-to-water field so its neighbourhood cooling propagates.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt

from .config import LULC_CLASSES
from .features import FEATURE_COLS

# A new water surface settles a few degrees below local air temperature
# (evaporative cooling + high heat capacity) — imposed directly because these
# mechanisms are not in the land-driver feature set. See simulate_intervention.
WATER_SURFACE_OFFSET = 2.0


def _scene_matrix(scene: dict) -> np.ndarray:
    """Stack scene drivers into an (N, n_features) matrix in FEATURE_COLS order."""
    return np.column_stack([np.asarray(scene[c], float).ravel()
                            for c in FEATURE_COLS])


def _eligible_mask(scene: dict, applies_to: list[str]) -> np.ndarray:
    lulc = np.asarray(scene["lulc"]).ravel()
    codes = [LULC_CLASSES[c] for c in applies_to]
    return np.isin(lulc, codes)


def apply_intervention(scene: dict, name: str, cfg: dict,
                       where: np.ndarray | None = None) -> dict:
    """Return a shallow-copied scene with `name` applied at `where` (flat mask).

    If `where` is None the intervention is applied to every eligible pixel.
    """
    spec = cfg["interventions"][name]
    grid = scene["grid"]
    elig = _eligible_mask(scene, spec["applies_to"])
    mask = elig if where is None else (elig & where)

    new = dict(scene)  # shallow copy; we replace only edited arrays
    for key in ("ndvi", "albedo", "built_frac", "bldg_height", "svf",
                "dist_water", "lulc"):
        new[key] = np.array(scene[key], copy=True)

    flat = {k: new[k].ravel() for k in ("ndvi", "albedo", "built_frac",
                                        "bldg_height", "svf", "lulc")}

    if "delta_albedo" in spec:
        flat["albedo"][mask] = np.clip(flat["albedo"][mask] + spec["delta_albedo"],
                                       0.03, 0.9)
    if "set_ndvi" in spec:
        flat["ndvi"][mask] = np.maximum(flat["ndvi"][mask], spec["set_ndvi"])
    if "set_built_frac" in spec:
        flat["built_frac"][mask] = spec["set_built_frac"]

    if spec.get("to_class") == "water":
        flat["lulc"][mask] = LULC_CLASSES["water"]
        flat["ndvi"][mask] = 0.02
        flat["albedo"][mask] = 0.06
        flat["built_frac"][mask] = 0.0
        flat["bldg_height"][mask] = 0.0
        flat["svf"][mask] = 0.95
        # Recompute distance-to-water so cooling propagates to neighbours.
        water = (new["lulc"].ravel() == LULC_CLASSES["water"])
        water2d = water.reshape(grid.shape)
        new["dist_water"] = (distance_transform_edt(~water2d)
                             * grid.resolution_m)
    return new


def predict_lst(scene: dict, model) -> np.ndarray:
    """Predict the LST raster for a scene with the trained model."""
    X = _scene_matrix(scene)
    return model.predict(X).reshape(scene["grid"].shape)


def simulate_intervention(scene: dict, model, name: str, cfg: dict,
                          where: np.ndarray | None = None) -> dict:
    """Return {delta, eligible, after_lst} for one intervention (deltaT<0 = cooling)."""
    grid = scene["grid"]
    spec = cfg["interventions"][name]
    base = predict_lst(scene, model)
    modified = apply_intervention(scene, name, cfg, where)
    after = predict_lst(modified, model)

    elig_flat = _eligible_mask(scene, spec["applies_to"])
    # A new water surface's temperature is governed by evaporation and thermal
    # inertia, not by the land drivers the model was trained on. Impose it
    # directly: a water pixel sits near (slightly below) local air temperature.
    if spec.get("to_class") == "water":
        conv = elig_flat if where is None else (elig_flat & where)
        air = np.asarray(scene["air_temp"], float).ravel()
        after_flat = after.ravel().copy()
        after_flat[conv] = np.minimum(after_flat[conv], air[conv] - WATER_SURFACE_OFFSET)
        after = after_flat.reshape(grid.shape)

    elig = elig_flat.reshape(grid.shape)
    return {"delta": after - base, "after_lst": after,
            "base_lst": base, "eligible": elig}


def optimize_interventions(scene: dict, model, hotspots: dict, cfg: dict) -> dict:
    """Greedily allocate the budget across interventions to cool hotspots.

    Returns a dict with per-pixel `assignment` (0=none, else 1..K), the
    achieved `delta_T` raster, and a `summary` table.
    """
    grid = scene["grid"]
    N = grid.nrows * grid.ncols
    names = list(cfg["interventions"].keys())
    budget = float(cfg["optimization"]["budget"])
    restrict = cfg["optimization"].get("restrict_to_hotspots", True)

    target = hotspots["hotspot_mask"].ravel() if restrict else np.ones(N, bool)

    # Per-intervention marginal cooling under full deployment.
    cooling = {}       # name -> flat cooling (positive degC) where eligible & target
    cost = {}          # name -> unit cost
    eligible = {}      # name -> flat eligibility (within target)
    for name in names:
        spec = cfg["interventions"][name]
        sim = simulate_intervention(scene, model, name, cfg)
        elig = sim["eligible"].ravel() & target
        benefit = np.where(elig, -sim["delta"].ravel(), 0.0)
        benefit = np.clip(benefit, 0.0, None)   # ignore any tiny warming noise
        cooling[name] = benefit
        eligible[name] = elig
        cost[name] = float(spec["unit_cost"])

    assignment = np.zeros(N, dtype=np.int16)
    delta_T = np.zeros(N, dtype=float)
    per_int = {name: {"pixels": 0, "cost": 0.0, "cooling_sum": 0.0}
               for name in names}
    spent = 0.0
    idx_of = {name: k for k, name in enumerate(names, start=1)}

    def _take(p, name, c, b):
        nonlocal spent
        assignment[p] = idx_of[name]
        delta_T[p] = -b                   # store as cooling (negative)
        spent += c
        per_int[name]["pixels"] += 1
        per_int[name]["cost"] += c
        per_int[name]["cooling_sum"] += b

    # "portfolio" = diversified: reserve an equal budget share for each
    # intervention and fill the highest-benefit pixels in its own niche first,
    # then use any leftover budget on the global cost-effectiveness optimum.
    # "greedy" = pure global cost-effectiveness optimum (the default).
    strategy = cfg["optimization"].get("strategy", "greedy")
    if strategy == "portfolio":
        share = budget / len(names)
        for name in names:
            idx = np.where(eligible[name] & (cooling[name] > 1e-3))[0]
            idx = idx[np.argsort(-cooling[name][idx])]   # hottest benefit first
            spent_i = 0.0
            for p in idx:
                if assignment[p] != 0:
                    continue
                if spent_i + cost[name] > share:
                    break
                _take(int(p), name, cost[name], cooling[name][p])
                spent_i += cost[name]

    # Global greedy pass (main pass for "greedy"; leftover fill for "portfolio").
    candidates = []
    for name in names:
        idx = np.where(eligible[name] & (cooling[name] > 1e-3))[0]
        for p in idx:
            b = cooling[name][p]
            candidates.append((b / cost[name], b, cost[name], int(p), name))
    candidates.sort(key=lambda t: t[0], reverse=True)  # best cooling-per-cost
    for eff, b, c, p, name in candidates:
        if assignment[p] != 0:
            continue                      # pixel already treated
        if spent + c > budget:
            continue                      # keep scanning for cheaper wins
        _take(p, name, c, b)

    # Summary metrics over the targeted (hotspot) area.
    treated = assignment > 0
    summary = {
        "budget": budget,
        "spent": spent,
        "n_treated": int(treated.sum()),
        "mean_cooling_treated": float(delta_T[treated].mean()) if treated.any() else 0.0,
        "total_cooling_degC": float(-delta_T.sum()),
        "per_intervention": {
            name: {
                "label": cfg["interventions"][name]["label"],
                "pixels": v["pixels"],
                "cost": v["cost"],
                "mean_cooling_degC": (v["cooling_sum"] / v["pixels"]) if v["pixels"] else 0.0,
            } for name, v in per_int.items()
        },
        "id_to_name": {k: name for k, name in enumerate(names, start=1)},
    }

    return {
        "assignment": assignment.reshape(grid.shape),
        "delta_T": delta_T.reshape(grid.shape),
        "summary": summary,
        "names": names,
    }
