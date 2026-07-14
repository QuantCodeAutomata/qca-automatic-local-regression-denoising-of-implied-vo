"""Tests for src/dupire.py."""

import numpy as np
import pytest

from src.black_scholes import bs_call_price
from src.svi_model import svi_implied_vol
from src.dupire import (
    dupire_lv_from_prices,
    calibrate_lv_direct,
    calibrate_lv_regularized,
    reprice_to_iv,
)

S0 = 1.0
T = 1.0
R = 0.0
D = 0.0
A = 0.030358
B = 0.0503815
RHO = -0.1
MV = 0.3
SIGMA_SVI = 0.048922

N = 20
K_MIN, K_MAX = 0.7, 1.3
K_ARR = np.linspace(K_MIN, K_MAX, N)
k_arr = np.log(K_ARR / S0)
IV_ARR = svi_implied_vol(k_arr, T, A, B, RHO, MV, SIGMA_SVI)
C_ARR = np.array([bs_call_price(S0, K, T, R, D, iv) for K, iv in zip(K_ARR, IV_ARR)])


def test_dupire_lv_from_prices_shape():
    sigma_lv = dupire_lv_from_prices(K_ARR, C_ARR, T, S0, R, D, IV_ARR)
    assert sigma_lv.shape == K_ARR.shape


def test_dupire_lv_boundary_nan():
    sigma_lv = dupire_lv_from_prices(K_ARR, C_ARR, T, S0, R, D, IV_ARR)
    assert np.isnan(sigma_lv[0])
    assert np.isnan(sigma_lv[-1])


def test_calibrate_lv_direct_shape():
    sigma_lv, err = calibrate_lv_direct(K_ARR, C_ARR, T, S0, R, D, IV_ARR)
    assert sigma_lv.shape == K_ARR.shape


def test_calibrate_lv_direct_in_bounds():
    sigma_lv, _ = calibrate_lv_direct(K_ARR, C_ARR, T, S0, R, D, IV_ARR)
    assert np.all(sigma_lv >= 0.001)
    assert np.all(sigma_lv <= 2.0)


def test_calibrate_lv_direct_calibration_error_finite():
    _, err = calibrate_lv_direct(K_ARR, C_ARR, T, S0, R, D, IV_ARR)
    assert np.isfinite(err)
    assert err >= 0.0


def test_calibrate_lv_direct_calibration_error():
    # Direct Dupire reprices local vols as flat BS vols—an approximation.
    # For ideal SVI prices on a 20-point grid the relative error is typically < 0.2.
    _, err = calibrate_lv_direct(K_ARR, C_ARR, T, S0, R, D, IV_ARR)
    assert err < 0.2


def test_calibrate_lv_regularized_shape():
    sigma_lv, _ = calibrate_lv_regularized(K_ARR, C_ARR, T, S0, R, D, IV_ARR)
    assert sigma_lv.shape == K_ARR.shape


def test_calibrate_lv_regularized_smoother_than_direct():
    sigma_direct, _ = calibrate_lv_direct(K_ARR, C_ARR, T, S0, R, D, IV_ARR)
    sigma_reg, _ = calibrate_lv_regularized(
        K_ARR, C_ARR, T, S0, R, D, IV_ARR, lam=1e-2,
    )
    # Second differences measure curvature; Tikhonov regularization penalises these
    def second_diff_norm(v):
        return float(np.sum((v[2:] - 2 * v[1:-1] + v[:-2]) ** 2))

    assert second_diff_norm(sigma_reg) <= second_diff_norm(sigma_direct) + 1e-8


def test_reprice_to_iv_roundtrip():
    # Constant vol: reprice→invert should recover original vol
    sigma_flat = 0.20 * np.ones(N)
    C_flat = np.array([bs_call_price(S0, K, T, R, D, 0.20) for K in K_ARR])
    model_ivs = reprice_to_iv(sigma_flat, K_ARR, T, S0, R, D)
    # Drop any NaN that may arise from near-zero prices at deep OTM strikes
    valid = np.isfinite(model_ivs)
    assert valid.sum() > N // 2
    np.testing.assert_allclose(model_ivs[valid], 0.20, atol=1e-5)
