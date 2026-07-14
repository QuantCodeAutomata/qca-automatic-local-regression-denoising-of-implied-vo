"""Tests for src/acmse.py."""

import numpy as np
import pytest

from src.acmse import (
    pilot_estimate,
    estimate_variance_nw,
    estimate_design_density,
    iterative_ph_selection,
)

# Small reproducible dataset: noisy quadratic on [0, 1]
rng = np.random.default_rng(42)
N = 20
X_DATA = np.linspace(0.0, 1.0, N)
Y_DATA = X_DATA ** 2 + 0.02 * rng.standard_normal(N)
WEIGHTS = np.ones(N)
H_GRID = np.linspace(0.1, 0.5, 5)
P_CANDIDATES = [1, 2]


def test_pilot_estimate_returns_tuple():
    result = pilot_estimate(X_DATA, Y_DATA, p_bar=2, h_grid=H_GRID)
    assert isinstance(result, tuple)
    assert len(result) == 2


def test_pilot_estimate_residuals_shape():
    h_bar, residuals = pilot_estimate(X_DATA, Y_DATA, p_bar=2, h_grid=H_GRID)
    assert residuals.shape == Y_DATA.shape


def test_pilot_estimate_h_in_grid():
    h_bar, _ = pilot_estimate(X_DATA, Y_DATA, p_bar=2, h_grid=H_GRID)
    assert float(h_bar) in [float(h) for h in H_GRID]


def test_estimate_variance_nw_nonneg():
    _, residuals = pilot_estimate(X_DATA, Y_DATA, p_bar=2, h_grid=H_GRID)
    tau2 = estimate_variance_nw(X_DATA, residuals, X_DATA, h=0.3, kernel_name="epanechnikov")
    assert np.all(tau2 >= 0.0)


def test_estimate_design_density_positive():
    g = estimate_design_density(X_DATA, WEIGHTS, X_DATA, h=0.3, kernel_name="epanechnikov")
    assert g.shape == X_DATA.shape
    assert np.all(g >= 0.0)


def test_iterative_ph_selection_returns_3tuple():
    result = iterative_ph_selection(
        X_DATA, Y_DATA, WEIGHTS,
        p_candidates=P_CANDIDATES, h_grid=H_GRID,
        max_iter=3, p_bar=2,
    )
    assert isinstance(result, tuple)
    assert len(result) == 3


def test_iterative_ph_selection_valid_p():
    p, h, info = iterative_ph_selection(
        X_DATA, Y_DATA, WEIGHTS,
        p_candidates=P_CANDIDATES, h_grid=H_GRID,
        max_iter=3, p_bar=2,
    )
    assert p in P_CANDIDATES


def test_iterative_ph_selection_valid_h():
    p, h, info = iterative_ph_selection(
        X_DATA, Y_DATA, WEIGHTS,
        p_candidates=P_CANDIDATES, h_grid=H_GRID,
        max_iter=3, p_bar=2,
    )
    assert h > 0.0


def test_iterative_ph_selection_converges():
    # With a very smooth function and loose tolerance, algorithm should converge
    x = np.linspace(0.0, 1.0, 20)
    y = x ** 2  # no noise – very easy case
    p, h, info = iterative_ph_selection(
        x, y, np.ones(20),
        p_candidates=P_CANDIDATES, h_grid=H_GRID,
        max_iter=20, tol=1e-4, p_bar=2,
    )
    assert info["converged"] is True


def test_iterative_ph_selection_info_keys():
    _, _, info = iterative_ph_selection(
        X_DATA, Y_DATA, WEIGHTS,
        p_candidates=P_CANDIDATES, h_grid=H_GRID,
        max_iter=3, p_bar=2,
    )
    for key in ("iterations", "converged", "acmse_history", "ph_history"):
        assert key in info
