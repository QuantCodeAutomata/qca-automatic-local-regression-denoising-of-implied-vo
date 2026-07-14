"""Tests for src/monte_carlo.py."""

import numpy as np
import pytest

from src.monte_carlo import (
    simulate_local_vol_paths,
    price_european_call_mc,
    price_asian_call_mc,
    make_lv_interpolator,
)
from src.black_scholes import bs_call_price

S0 = 1.0
T = 1.0
R = 0.0
D = 0.0
SIGMA = 0.20
N_PATHS = 1000
N_STEPS = 50

# Simple constant local vol function
def flat_lv(t, S):
    return SIGMA


def test_simulate_paths_shape():
    paths = simulate_local_vol_paths(
        S0, T, R, D, flat_lv, n_paths=N_PATHS, n_steps=N_STEPS, seed=0
    )
    # antithetic=True (default): actual paths = 2*(N_PATHS//2) = N_PATHS for even N_PATHS
    assert paths.shape == (N_PATHS, N_STEPS + 1)


def test_simulate_paths_initial_spot():
    paths = simulate_local_vol_paths(
        S0, T, R, D, flat_lv, n_paths=N_PATHS, n_steps=N_STEPS, seed=0
    )
    np.testing.assert_array_equal(paths[:, 0], S0)


def test_simulate_paths_positive():
    paths = simulate_local_vol_paths(
        S0, T, R, D, flat_lv, n_paths=N_PATHS, n_steps=N_STEPS, seed=0
    )
    assert np.all(paths > 0.0)


def test_price_european_call_mc_positive():
    # Deep ITM: S0=1.0, K=0.8 -> price definitely > 0
    price = price_european_call_mc(
        S0=S0, K=0.8, T=T, r=R, d=D, sigma_lv_func=flat_lv,
        n_paths=N_PATHS, n_steps=N_STEPS, seed=42,
    )
    assert price > 0.0


def test_price_european_call_mc_intrinsic():
    # MC price should be >= intrinsic value with large tolerance for MC noise
    K = 0.8
    intrinsic = max(S0 * np.exp(-D * T) - K * np.exp(-R * T), 0.0)
    price = price_european_call_mc(
        S0=S0, K=K, T=T, r=R, d=D, sigma_lv_func=flat_lv,
        n_paths=N_PATHS, n_steps=N_STEPS, seed=42,
    )
    # MC estimates have variance; allow generous tolerance
    assert price >= intrinsic - 0.02


def test_price_european_call_mc_close_to_bs():
    # Flat LV should give price close to BS with sufficient paths
    K = 1.0
    bs_price = bs_call_price(S0, K, T, R, D, SIGMA)
    mc_price = price_european_call_mc(
        S0=S0, K=K, T=T, r=R, d=D, sigma_lv_func=flat_lv,
        n_paths=N_PATHS, n_steps=N_STEPS, seed=42,
    )
    # Allow 5% relative error given limited paths
    assert abs(mc_price - bs_price) / bs_price < 0.05


def test_price_asian_call_mc_positive():
    price = price_asian_call_mc(
        S0=S0, K=S0, T=T, r=R, d=D, sigma_lv_func=flat_lv,
        M=12, n_paths=N_PATHS, n_steps=N_STEPS, seed=42,
    )
    assert price > 0.0


def test_make_lv_interpolator_callable():
    K_arr = np.linspace(0.8, 1.2, 10)
    sigma_lv = 0.2 * np.ones(10)
    lv_func = make_lv_interpolator(K_arr, sigma_lv, T=1.0)
    assert callable(lv_func)
    val = lv_func(0.0, 1.0)
    assert isinstance(val, float)


def test_make_lv_interpolator_interior():
    K_arr = np.linspace(0.8, 1.2, 10)
    sigma_lv = 0.2 * np.ones(10)
    lv_func = make_lv_interpolator(K_arr, sigma_lv, T=1.0)
    assert lv_func(0.0, 1.0) == pytest.approx(0.2, abs=1e-6)


def test_make_lv_interpolator_clamps_extrapolation():
    K_arr = np.array([0.8, 0.9, 1.0, 1.1, 1.2])
    sigma_lv = np.array([0.25, 0.22, 0.20, 0.22, 0.25])
    lv_func = make_lv_interpolator(K_arr, sigma_lv, T=1.0)
    # Below domain: clamped to sigma_lv[0]
    assert lv_func(0.0, 0.5) == pytest.approx(0.25, abs=1e-8)
    # Above domain: clamped to sigma_lv[-1]
    assert lv_func(0.0, 2.0) == pytest.approx(0.25, abs=1e-8)
