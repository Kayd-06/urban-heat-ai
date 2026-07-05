"""Matplotlib helpers for maps and charts (used by the pipeline & notebooks)."""
from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

from .config import LULC_COLORS, LULC_NAMES


def _extent(grid):
    min_lon, min_lat, max_lon, max_lat = grid.bbox
    return [min_lon, max_lon, min_lat, max_lat]


def plot_lulc(scene, ax=None):
    grid = scene["grid"]
    codes = sorted(LULC_NAMES)
    cmap = ListedColormap([LULC_COLORS[c] for c in codes])
    norm = BoundaryNorm([c - 0.5 for c in codes] + [codes[-1] + 0.5], cmap.N)
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    ax.imshow(scene["lulc"], cmap=cmap, norm=norm, extent=_extent(grid))
    ax.set_title(f"Land use / land cover — {grid.city}")
    handles = [plt.Rectangle((0, 0), 1, 1, color=LULC_COLORS[c]) for c in codes]
    ax.legend(handles, [LULC_NAMES[c] for c in codes],
              loc="lower right", fontsize=7, framealpha=0.9)
    return ax


def plot_raster(arr, grid, title, cmap="inferno", ax=None, label="°C"):
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    im = ax.imshow(arr, cmap=cmap, extent=_extent(grid))
    ax.set_title(title)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=label)
    return ax


def plot_hotspots(scene, hot, ax=None):
    grid = scene["grid"]
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    ax.imshow(hot["hsi"], cmap="inferno", extent=_extent(grid))
    # overlay hotspot outline
    mask = hot["hotspot_mask"].astype(float)
    ax.contour(np.flipud(mask), levels=[0.5], colors="cyan", linewidths=1.2,
               extent=_extent(grid))
    ax.set_title(f"Heat-stress index & hotspots — {grid.city}")
    return ax


def plot_importance(importance: dict, ax=None, title="Driver importance"):
    ax = ax or plt.subplots(figsize=(6, 4))[1]
    names = list(importance.keys())[::-1]
    vals = [importance[n] for n in names]
    ax.barh(names, vals, color="#d7301f")
    ax.set_title(title)
    ax.set_xlabel("Permutation importance (Δ R²)")
    return ax


def plot_intervention_map(scene, opt, cfg, ax=None):
    from .config import LULC_CLASSES  # noqa
    grid = scene["grid"]
    names = opt["names"]
    palette = ["#00000000", "#4575b4", "#91cf60", "#1a9850", "#2c7fb8"]
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    ax.imshow(scene["lst"], cmap="Greys", extent=_extent(grid), alpha=0.5)
    assign = opt["assignment"]
    cmap = ListedColormap(palette[: len(names) + 1])
    norm = BoundaryNorm(np.arange(-0.5, len(names) + 1), cmap.N)
    ax.imshow(np.ma.masked_where(assign == 0, assign), cmap=cmap, norm=norm,
              extent=_extent(grid))
    handles = [plt.Rectangle((0, 0), 1, 1, color=palette[k])
               for k in range(1, len(names) + 1)]
    labels = [cfg["interventions"][n]["label"] for n in names]
    ax.legend(handles, labels, loc="lower right", fontsize=7, framealpha=0.9)
    ax.set_title(f"Optimised cooling interventions — {grid.city}")
    return ax
