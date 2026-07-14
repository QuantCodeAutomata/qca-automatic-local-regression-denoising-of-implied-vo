"""Tests for src/smoother.py."""

import numpy as np
import pytest

from src.svi_model import generate_synthetic_iv_slice
from src.smoother import smooth_iv_slice, smooth_iv_surface

# SVI parameters
A = 0.030358
B = 0.0503815
RHO = -0.1
M = 0.3
SIGMA_SVI = 0.048922
T = 1.0
S0 = 1.0
R = 0.0
D = 0.0
N_STRIKES = 20
NOISE_STD = 0.01

# Small grids for speed; minimum frac ensures enough points per window
P_CANDIDATES = [1, 2]
BANDWIDTH_FRACS = np.linspace(0.2, 0.6, 5)
KERNEL = "gaussian"   # infinite support avoids empty-window NaNs

# Build shared data once
K_GRID, F, k_grid, IV_IDEAL, IV_NOISY = generate_synthetic_iv_slice(
    S0, T, R, D, n_strikes=N_STRIKES, k_min=-0.3, k_max=0.6,
    a=A, b=B, rho=RHO, m=M, sigma_svi=SIGMA_SVI,
    noise_std=NOISE_STD, seed=0,
)


def _make_result():
    return smooth_iv_slice(
        strikes=K_GRID,
        ivs=IV_NOISY,
        kernel_name=KERNEL,
        p_candidates=P_CANDIDATES,
        bandwidth_fracs=BANDWIDTH_FRACS,
        max_iter=3,
    )


def test_smooth_iv_slice_returns_dict():
    result = _make_result()
    for key in ("iv_smooth", "p_opt", "h_opt", "eval_strikes", "info"):
        assert key in result


def test_smooth_iv_slice_output_length():
    result = _make_result()
    assert len(result["iv_smooth"]) == len(result["eval_strikes"])


def test_smooth_iv_slice_output_matches_default_eval_strikes():
    # Default eval_strikes equals input strikes
    result = _make_result()
    np.testing.assert_array_equal(result["eval_strikes"], K_GRID)


def test_smooth_iv_slice_reduces_noise():
    result = _make_result()
    iv_smooth = result["iv_smooth"]

    # Gaussian kernel produces finite values at all eval points
    mask = np.isfinite(iv_smooth)
    assert mask.sum() >= N_STRIKES // 2, "Too few finite smoothed values"

    rmse_noisy = np.sqrt(np.mean((IV_NOISY[mask] - IV_IDEAL[mask]) ** 2))
    rmse_smooth = np.sqrt(np.mean((iv_smooth[mask] - IV_IDEAL[mask]) ** 2))
    assert rmse_smooth <= rmse_noisy + 1e-4


def test_smooth_iv_slice_valid_p():
    result = _make_result()
    assert result["p_opt"] in P_CANDIDATES


def test_smooth_iv_slice_valid_h():
    result = _make_result()
    assert result["h_opt"] > 0.0


def test_smooth_iv_surface_multi_maturity():
    maturities = [0.5, 1.0]
    strikes_by_mat = {}
    ivs_by_mat = {}
    for T_i in maturities:
        K_i, _, _, iv_i, iv_noisy_i = generate_synthetic_iv_slice(
            S0, T_i, R, D, n_strikes=N_STRIKES, k_min=-0.3, k_max=0.6,
            a=A, b=B, rho=RHO, m=M, sigma_svi=SIGMA_SVI,
            noise_std=NOISE_STD, seed=int(T_i * 100),
        )
        strikes_by_mat[T_i] = K_i
        ivs_by_mat[T_i] = iv_noisy_i

    results = smooth_iv_surface(
        strikes_by_mat, ivs_by_mat,
        kernel_name=KERNEL,
        p_candidates=P_CANDIDATES,
        bandwidth_fracs=BANDWIDTH_FRACS,
        max_iter=3,
    )
    assert set(results.keys()) == set(maturities)
    for T_i in maturities:
        assert "iv_smooth" in results[T_i]
