"""Tests for src/black_scholes.py."""

import numpy as np
import pytest

from src.black_scholes import (
    bs_call_price,
    bs_put_price,
    bs_vega,
    bs_theta_call,
    implied_vol_from_price,
    iv_array,
)

S = 1.0
T = 1.0
R = 0.0
D = 0.0
SIGMA = 0.2
K_ATM = 1.0
K_ARR = np.array([0.8, 0.9, 1.0, 1.1, 1.2])


def test_bs_call_put_parity():
    for K in K_ARR:
        C = bs_call_price(S, K, T, R, D, SIGMA)
        P = bs_put_price(S, K, T, R, D, SIGMA)
        # C - P = S*exp(-d*T) - K*exp(-r*T)
        parity = S * np.exp(-D * T) - K * np.exp(-R * T)
        assert C - P == pytest.approx(parity, abs=1e-10)


def test_bs_call_nonnegative():
    for K in K_ARR:
        assert bs_call_price(S, K, T, R, D, SIGMA) >= 0.0


def test_bs_call_intrinsic():
    for K in K_ARR:
        C = bs_call_price(S, K, T, R, D, SIGMA)
        intrinsic = max(S * np.exp(-D * T) - K * np.exp(-R * T), 0.0)
        assert C >= intrinsic - 1e-10


def test_implied_vol_roundtrip():
    for K in K_ARR:
        price = bs_call_price(S, K, T, R, D, SIGMA)
        iv = implied_vol_from_price(price, S, K, T, R, D, option_type="c")
        assert iv == pytest.approx(SIGMA, abs=1e-6)


def test_bs_vega_positive():
    for K in K_ARR:
        vega = bs_vega(S, K, T, R, D, SIGMA)
        assert vega > 0.0


def test_iv_array_vectorized():
    prices = np.array([bs_call_price(S, K, T, R, D, SIGMA) for K in K_ARR])
    ivs = iv_array(prices, S, K_ARR, T, R, D, option_type="c")
    assert ivs.shape == K_ARR.shape
    np.testing.assert_allclose(ivs, SIGMA, atol=1e-6)


def test_bs_theta_call_positive():
    # Positive-convention theta (dC/dT) should be positive for zero rates/dividends
    theta = bs_theta_call(S, K_ATM, T, R, D, SIGMA)
    assert theta > 0.0


def test_edge_case_near_expiry():
    T_tiny = 0.001
    # Should compute without raising
    C = bs_call_price(S, K_ATM, T_tiny, R, D, SIGMA)
    assert C >= 0.0
    P = bs_put_price(S, K_ATM, T_tiny, R, D, SIGMA)
    assert P >= 0.0
    vega = bs_vega(S, K_ATM, T_tiny, R, D, SIGMA)
    assert np.isfinite(vega)
