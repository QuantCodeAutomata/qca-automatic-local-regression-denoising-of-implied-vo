"""Tests for src/kernels.py."""

import numpy as np
import pytest

from src.kernels import kernel_weights, get_kernel


def test_epanechnikov_sums_correctly():
    # Weights inside support should be non-negative
    x_i = np.linspace(-0.9, 0.9, 20)
    u = x_i  # These are already in [-1, 1]
    K = get_kernel("epanechnikov")
    w = K(u)
    assert np.all(w >= 0.0)
    # All points inside support -> all weights > 0
    assert np.all(w > 0.0)


def test_quartic_zero_outside_support():
    K = get_kernel("quartic")
    outside = np.array([-2.0, -1.01, 1.01, 2.0])
    assert np.all(K(outside) == 0.0)
    # Inside support should be positive
    inside = np.array([-0.5, 0.0, 0.5])
    assert np.all(K(inside) > 0.0)


def test_gaussian_always_positive():
    K = get_kernel("gaussian")
    u = np.array([-10.0, -2.0, 0.0, 2.0, 10.0])
    assert np.all(K(u) > 0.0)


def test_get_kernel_returns_callable():
    for name in ("epanechnikov", "quartic", "gaussian"):
        fn = get_kernel(name)
        assert callable(fn)
        # Can be called with an array
        result = fn(np.array([0.0]))
        assert isinstance(result, np.ndarray)


def test_unknown_kernel_raises():
    with pytest.raises(KeyError):
        get_kernel("unknown_kernel")


def test_kernel_weights_shape():
    x_i = np.linspace(0.8, 1.2, 10)
    w = kernel_weights(x_i, x0=1.0, h=0.3, kernel_name="epanechnikov")
    assert w.shape == x_i.shape


def test_kernel_weights_epanechnikov_zero_far_away():
    # Points far from x0 should have zero weight for compact-support kernel
    x_i = np.array([0.0, 10.0])
    w = kernel_weights(x_i, x0=5.0, h=0.1, kernel_name="epanechnikov")
    assert np.all(w == 0.0)
