"""Simplified surface energy balance for land-surface temperature (LST).

This module is the *physics* in "physics-informed". It provides a small,
interpretable, closed-form relationship between LST and the urban-climate
drivers, derived from the surface energy balance:

    Rn = H + LE + G          (net radiation = sensible + latent + storage)

Rather than solve it numerically we use a linearised surrogate in which
each physical process contributes an additive term with a *physically
constrained sign*:

  + absorbed shortwave   ~ (1 - albedo) * insolation      (warming)
  - evapotranspiration   ~ NDVI                            (cooling)
  - open-water cooling   ~ proximity to water              (cooling)
  + anthropogenic/impervious storage ~ built fraction      (warming)
  + heat storage in mass ~ building height                 (warming)
  + canyon trapping      ~ (1 - sky-view-factor)           (warming)
  - ventilation          ~ wind speed                      (cooling)
  + background advection ~ air temperature                 (warming)

The *same* term construction is used by:
  * the synthetic data generator (to create physically plausible LST), and
  * the physics-informed model (whose linear prior is fit — with the signs
    above enforced — and whose ML stage learns only the residual).

Keeping one source of truth means scenario perturbations (e.g. raising
albedo for cool roofs) always move LST in the physically correct direction.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Scale over which open water cools its surroundings (metres).
WATER_SCALE_M = 500.0
# Reference building height for normalising the storage term (metres).
REF_HEIGHT_M = 40.0

# Names of the physical terms, in fixed order. These are the columns fed to
# the linear physics prior.
TERM_NAMES = [
    "absorbed_shortwave",   # (1 - albedo) * solar
    "evapotranspiration",   # ndvi
    "water_proximity",      # exp(-dist_water / scale)
    "built_fraction",       # built_frac
    "storage_mass",         # bldg_height / REF_HEIGHT
    "canyon_trapping",      # 1 - svf
    "ventilation",          # wind
    "air_advection",        # air_temp
]

# Sign each term is *required* to have in the prior (monotonicity w.r.t.
# LST). +1 warming, -1 cooling. Used both to synthesise data and to
# constrain the fitted prior.
TERM_SIGNS = np.array([+1, -1, -1, +1, +1, +1, -1, +1], dtype=float)


@dataclass
class PhysicsCoeffs:
    """Coefficients for the linear energy-balance surrogate (physical magnitudes)."""
    absorbed_shortwave: float = 14.0
    evapotranspiration: float = 9.0
    water_proximity: float = 6.0
    built_fraction: float = 5.0
    storage_mass: float = 4.0
    canyon_trapping: float = 3.5
    ventilation: float = 1.2
    air_advection: float = 1.0
    intercept: float = 0.0

    def as_vector(self) -> np.ndarray:
        return np.array(
            [getattr(self, n) for n in TERM_NAMES], dtype=float
        )


def build_terms(drivers: dict[str, np.ndarray]) -> np.ndarray:
    """Turn a dict of driver rasters into the (N, 8) physical-term matrix.

    `drivers` values may be 2-D rasters or 1-D flattened arrays; the terms
    are returned flattened to (N, n_terms).
    """
    def f(key):
        return np.asarray(drivers[key], dtype=float).ravel()

    albedo = f("albedo")
    solar = f("solar") if "solar" in drivers else np.ones_like(albedo)
    ndvi = f("ndvi")
    dist_water = f("dist_water")
    built_frac = f("built_frac")
    bldg_height = f("bldg_height")
    svf = f("svf")
    wind = f("wind")
    air_temp = f("air_temp")

    terms = np.column_stack([
        (1.0 - albedo) * solar,                     # absorbed_shortwave
        ndvi,                                       # evapotranspiration
        np.exp(-dist_water / WATER_SCALE_M),        # water_proximity
        built_frac,                                 # built_fraction
        bldg_height / REF_HEIGHT_M,                 # storage_mass
        (1.0 - svf),                                # canyon_trapping
        wind,                                       # ventilation
        air_temp,                                   # air_advection
    ])
    return terms


def energy_balance_lst(
    drivers: dict[str, np.ndarray], coeffs: PhysicsCoeffs
) -> np.ndarray:
    """Analytical (physics-prior) LST for the given drivers, flattened."""
    terms = build_terms(drivers)
    signed = coeffs.as_vector() * TERM_SIGNS
    return coeffs.intercept + terms @ signed
