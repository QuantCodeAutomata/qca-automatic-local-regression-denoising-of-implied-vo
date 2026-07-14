"""Tests for src/local_poly.py."""

import numpy as np
import pytest

from src.local_poly import vandermonde_local, local_poly_fit, local_poly_predict, loocv_score

rng = np.random.default_rng(0)
X_DATA = np.linspace(0.0, 1.0, 30)


def test_vandermonde_shape():
    for p in (0, 1, 2, 3):
        V = vandermonde_local(X_DATA, x0=0.5, p=p)
        assert V.shape == (len(X_DATA), p + 1)


def test_vandermonde_first_column_ones():
    V = vandermonde_local(X_DATA, x0=0.5, p=2)
    np.testing.assert_array_equal(V[:, 0], 1.0)


def test_local_poly_fit_constant():
    y = np.ones(len(X_DATA))
    alpha, ok = local_poly_fit(X_DATA, y, x0=0.5, p=0, h=0.5, kernel_name="gaussian")
    assert ok
    assert alpha[0] == pytest.approx(1.0, abs=1e-8)


def test_local_poly_fit_linear():
    # y = 3x + 1; at x0=0.5, value=2.5, slope=3
    y = 3.0 * X_DATA + 1.0
    alpha, ok = local_poly_fit(X_DATA, y, x0=0.5, p=1, h=0.5, kernel_name="gaussian")
    assert ok
    assert alpha[0] == pytest.approx(2.5, abs=1e-8)
    assert alpha[1] == pytest.approx(3.0, abs=1e-8)


def test_local_poly_fit_returns_false_on_empty_window():
    # Very small bandwidth with Epanechnikov: no points in window
    alpha, ok = local_poly_fit(
        X_DATA, np.zeros_like(X_DATA), x0=0.5, p=1, h=1e-6,
        kernel_name="epanechnikov",
    )
    assert not ok
    assert alpha is None


def test_local_poly_predict_shape():
    y = X_DATA ** 2
    eval_pts = np.linspace(0.1, 0.9, 15)
    preds = local_poly_predict(X_DATA, y, eval_pts, p=2, h=0.3, kernel_name="gaussian")
    assert preds.shape == (15,)


def test_local_poly_predict_recovers_linear():
    y = 2.0 * X_DATA + 0.5
    eval_pts = np.array([0.25, 0.5, 0.75])
    preds = local_poly_predict(X_DATA, y, eval_pts, p=1, h=0.5, kernel_name="gaussian")
    expected = 2.0 * eval_pts + 0.5
    np.testing.assert_allclose(preds, expected, atol=1e-7)


def test_loocv_score_finite():
    y = X_DATA ** 2 + 0.01 * rng.standard_normal(len(X_DATA))
    score = loocv_score(X_DATA, y, p=2, h=0.3, kernel_name="gaussian")
    assert np.isfinite(score)
    assert score >= 0.0


def test_loocv_score_decreases_then_increases():
    # Generate noisy quadratic data; CV should be minimised at intermediate h
    np.random.seed(7)
    x = np.linspace(0.0, 1.0, 40)
    y = x ** 2 + 0.02 * np.random.randn(40)
    h_grid = np.array([0.05, 0.1, 0.2, 0.4, 0.8])
    scores = [loocv_score(x, y, p=1, h=h, kernel_name="gaussian") for h in h_grid]
    finite_scores = [s for s in scores if np.isfinite(s)]
    assert len(finite_scores) >= 3
    min_idx = np.argmin(finite_scores)
    # Minimum should not be at the very last position (overly large h should be worse)
    assert min_idx < len(finite_scores) - 1
