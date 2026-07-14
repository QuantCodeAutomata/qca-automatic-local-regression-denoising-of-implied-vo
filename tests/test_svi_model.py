"""Tests for src/svi_model.py."""

import numpy as np
import pytest

from src.svi_model import (
    svi_total_variance,
    svi_implied_vol,
    generate_synthetic_iv_slice,
    check_svi_no_butterfly_arbitrage,
)

# Standard SVI parameters used throughout
A = 0.030358
B = 0.0503815
RHO = -0.1
M = 0.3
SIGMA_SVI = 0.048922
T = 1.0
S0 = 1.0
R = 0.0
D = 0.0
K_GRID = np.linspace(-0.3, 0.6, 20)


def test_svi_total_variance_shape():
    w = svi_total_variance(K_GRID, A, B, RHO, M, SIGMA_SVI)
    assert w.shape == K_GRID.shape


def test_svi_total_variance_nonnegative():
    w = svi_total_variance(K_GRID, A, B, RHO, M, SIGMA_SVI)
    assert np.all(w >= 0)


def test_svi_implied_vol_shape():
    iv = svi_implied_vol(K_GRID, T, A, B, RHO, M, SIGMA_SVI)
    assert iv.shape == K_GRID.shape


def test_svi_implied_vol_smile():
    # ATM log-moneyness k=0; IV should be in a reasonable range
    iv_atm = svi_implied_vol(np.array([0.0]), T, A, B, RHO, M, SIGMA_SVI)[0]
    assert 0.1 <= iv_atm <= 0.5


def test_generate_synthetic_iv_slice_returns_dict():
    # Function returns a 5-tuple: (K_grid, F, k_grid, iv_ideal, iv_noisy)
    result = generate_synthetic_iv_slice(
        S0, T, R, D, n_strikes=20, k_min=-0.3, k_max=0.6,
        a=A, b=B, rho=RHO, m=M, sigma_svi=SIGMA_SVI, noise_std=0.0, seed=0,
    )
    assert len(result) == 5
    K_grid, F, k_grid, iv_ideal, iv_noisy = result
    assert K_grid.shape == (20,)
    assert k_grid.shape == (20,)
    assert iv_ideal.shape == (20,)
    assert iv_noisy.shape == (20,)
    assert isinstance(float(F), float)


def test_generate_synthetic_iv_slice_noise_applied():
    _, _, _, iv_ideal, iv_noisy = generate_synthetic_iv_slice(
        S0, T, R, D, n_strikes=20, k_min=-0.3, k_max=0.6,
        a=A, b=B, rho=RHO, m=M, sigma_svi=SIGMA_SVI, noise_std=0.01, seed=42,
    )
    # With seed and noise_std > 0, noisy != ideal
    assert not np.allclose(iv_ideal, iv_noisy)


def test_svi_no_butterfly():
    result = check_svi_no_butterfly_arbitrage(A, B, RHO, M, SIGMA_SVI)
    assert isinstance(result, bool)
    # These paper parameters should satisfy no-butterfly conditions
    assert result is True


def test_svi_robustness_different_seeds():
    _, _, _, _, iv_noisy_1 = generate_synthetic_iv_slice(
        S0, T, R, D, n_strikes=20, k_min=-0.3, k_max=0.6,
        a=A, b=B, rho=RHO, m=M, sigma_svi=SIGMA_SVI, noise_std=0.01, seed=1,
    )
    _, _, _, _, iv_noisy_2 = generate_synthetic_iv_slice(
        S0, T, R, D, n_strikes=20, k_min=-0.3, k_max=0.6,
        a=A, b=B, rho=RHO, m=M, sigma_svi=SIGMA_SVI, noise_std=0.01, seed=2,
    )
    assert not np.allclose(iv_noisy_1, iv_noisy_2)
