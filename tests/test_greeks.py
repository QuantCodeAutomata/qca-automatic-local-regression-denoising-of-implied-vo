"""Tests for src/greeks.py."""

import numpy as np
import pytest

from src.greeks import compute_delta_gamma, sweep_greeks
from src.black_scholes import bs_call_price

T = 1.0
K = 1.0
R = 0.0
D = 0.0
SIGMA = 0.20
S = 1.0


def make_pricing_func(K=K, T=T, r=R, d=D, sigma=SIGMA):
    """Return a BS call pricing function V(S') = bs_call(S', K, T, r, d, sigma)."""
    def price(Sp):
        return bs_call_price(Sp, K, T, r, d, sigma)
    return price


def make_factory(K=K, T=T, r=R, d=D, sigma=SIGMA):
    """pricing_func_factory: given spot S returns a pricing function of S'."""
    def factory(S_current):
        def price(Sp):
            return bs_call_price(Sp, K, T, r, d, sigma)
        return price
    return factory


def test_compute_delta_gamma_returns_two_floats():
    pf = make_pricing_func()
    result = compute_delta_gamma(pf, S)
    assert isinstance(result, tuple)
    assert len(result) == 2
    delta, gamma = result
    assert isinstance(float(delta), float)
    assert isinstance(float(gamma), float)


def test_delta_european_call_range():
    pf = make_pricing_func()
    delta, _ = compute_delta_gamma(pf, S)
    assert 0.0 <= delta <= 1.0


def test_gamma_positive_for_call():
    pf = make_pricing_func()
    _, gamma = compute_delta_gamma(pf, S)
    assert gamma > 0.0


def test_delta_atm_near_half():
    # ATM call delta under BS with zero drift should be close to N(d1) ≈ 0.54
    pf = make_pricing_func()
    delta, _ = compute_delta_gamma(pf, S)
    assert 0.4 <= delta <= 0.7


def test_delta_itm_higher_than_otm():
    # Delta for ITM (K=0.8) should exceed delta for OTM (K=1.2)
    pf_itm = make_pricing_func(K=0.8)
    pf_otm = make_pricing_func(K=1.2)
    delta_itm, _ = compute_delta_gamma(pf_itm, S)
    delta_otm, _ = compute_delta_gamma(pf_otm, S)
    assert delta_itm > delta_otm


def test_sweep_greeks_returns_dict():
    S_grid = np.linspace(0.8, 1.2, 5)
    result = sweep_greeks(S_grid, make_factory())
    assert isinstance(result, dict)
    for key in ("S", "delta", "gamma"):
        assert key in result


def test_sweep_greeks_shape():
    S_grid = np.linspace(0.8, 1.2, 5)
    result = sweep_greeks(S_grid, make_factory())
    assert len(result["S"]) == len(S_grid)
    assert len(result["delta"]) == len(S_grid)
    assert len(result["gamma"]) == len(S_grid)


def test_sweep_greeks_delta_monotone():
    # Call delta should increase as S increases
    S_grid = np.linspace(0.7, 1.3, 7)
    result = sweep_greeks(S_grid, make_factory())
    # Delta array should be roughly increasing
    assert result["delta"][0] < result["delta"][-1]


def test_sweep_greeks_gamma_positive():
    S_grid = np.linspace(0.8, 1.2, 5)
    result = sweep_greeks(S_grid, make_factory())
    assert np.all(result["gamma"] > 0.0)
