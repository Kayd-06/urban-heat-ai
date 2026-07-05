"""Physics-informed hybrid LST model + driver analysis.

Architecture (two ways physics is injected):

  1. **Energy-balance prior.** A linear model on the physical terms from
     `physics.build_terms`, fit with *non-negative* coefficients so every
     term keeps its physically-correct sign (albedo cools, built-up warms,
     ...). This anchors the model in the surface energy balance and keeps
     extrapolation under interventions physically sane.

  2. **Monotonic residual learner.** A gradient-boosted tree model
     (`HistGradientBoostingRegressor`) learns the nonlinear residual the
     linear prior misses (interactions, saturation), but is constrained to
     be monotonic in each driver's physical direction (`features.MONOTONIC_CST`).

  final LST = energy-balance prior  +  monotonic residual

Because both stages are monotonic in the physical drivers, simulated cooling
interventions can never produce an unphysical *warming* response, which is
what makes the scenario engine trustworthy.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .features import FEATURE_COLS, monotonic_vector, scene_to_frame
from .physics import TERM_NAMES, TERM_SIGNS, build_terms


def _x_to_drivers(X: np.ndarray) -> dict[str, np.ndarray]:
    """Map an (N, n_features) matrix (FEATURE_COLS order) to a drivers dict."""
    return {col: X[:, i] for i, col in enumerate(FEATURE_COLS)}


class PhysicsInformedLST(BaseEstimator, RegressorMixin):
    """Energy-balance prior + monotonic gradient-boosted residual."""

    def __init__(self, gbm_params: dict | None = None):
        self.gbm_params = gbm_params or {}

    def fit(self, X, y):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        drivers = _x_to_drivers(X)

        # --- 1. Physics prior: non-negative linear on signed terms -----
        terms = build_terms(drivers)               # (N, n_terms)
        signed = terms * TERM_SIGNS                 # enforce physical signs
        self.prior_ = LinearRegression(positive=True).fit(signed, y)
        prior_pred = self.prior_.predict(signed)

        # --- 2. Monotonic residual learner -----------------------------
        residual = y - prior_pred
        self.gbm_ = HistGradientBoostingRegressor(
            monotonic_cst=monotonic_vector(),
            random_state=0,
            **self.gbm_params,
        ).fit(X, residual)

        # store standardized physics contributions for interpretation
        contrib = self.prior_.coef_ * signed.std(axis=0)
        self.prior_contrib_ = dict(zip(TERM_NAMES, contrib))
        self.is_fitted_ = True
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        drivers = _x_to_drivers(X)
        signed = build_terms(drivers) * TERM_SIGNS
        return self.prior_.predict(signed) + self.gbm_.predict(X)


@dataclass
class TrainedModel:
    """Bundle of a fitted model, its metrics and driver analysis."""
    model: PhysicsInformedLST
    metrics: dict
    importance: dict            # feature -> permutation importance (degC)
    prior_contrib: dict         # physical term -> standardized contribution
    feature_cols: list = field(default_factory=lambda: list(FEATURE_COLS))


def train_model(scene: dict, cfg: dict) -> TrainedModel:
    """Train the physics-informed model on a scene and analyse drivers."""
    frame = scene_to_frame(scene)
    X = frame[FEATURE_COLS].to_numpy(float)
    y = frame["lst"].to_numpy(float)

    mcfg = cfg["model"]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=mcfg["test_size"],
        random_state=cfg["project"]["seed"])

    gbm_params = dict(
        max_iter=mcfg["gbm"]["max_iter"],
        learning_rate=mcfg["gbm"]["learning_rate"],
        max_depth=mcfg["gbm"]["max_depth"],
        l2_regularization=mcfg["gbm"]["l2_regularization"],
    )
    model = PhysicsInformedLST(gbm_params=gbm_params).fit(Xtr, ytr)

    pred = model.predict(Xte)
    metrics = {
        "r2": float(r2_score(yte, pred)),
        "rmse": float(np.sqrt(mean_squared_error(yte, pred))),
        "mae": float(mean_absolute_error(yte, pred)),
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
    }

    # Driver analysis: permutation importance on the held-out set.
    pi = permutation_importance(
        model, Xte, yte, n_repeats=10,
        random_state=cfg["project"]["seed"], scoring="r2")
    importance = {c: float(v) for c, v in zip(FEATURE_COLS, pi.importances_mean)}

    return TrainedModel(
        model=model,
        metrics=metrics,
        importance=dict(sorted(importance.items(),
                               key=lambda kv: kv[1], reverse=True)),
        prior_contrib=dict(sorted(model.prior_contrib_.items(),
                                  key=lambda kv: abs(kv[1]), reverse=True)),
    )
