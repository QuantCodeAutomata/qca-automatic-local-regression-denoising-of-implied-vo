"""
dupire.py — Finite-difference Dupire local volatility calibration.

Implements the Dupire (1994) formula in the strike-space representation and
provides two calibration paths: direct formula application and Tikhonov-
regularised numerical optimisation.
"""

import numpy as np
from typing import Optional, Tuple
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from src.black_scholes import (
    bs_call_price, bs_theta_call, implied_vol_from_price,
    bs_call_price_vec, bs_vega_vec, bs_theta_call_vec,
)


def dupire_lv_from_prices(
    K_arr: np.ndarray,
    C_arr: np.ndarray,
    T: float,
    S0: float,
    r: float,
    d: float,
    iv_arr: np.ndarray,
) -> np.ndarray:
    """Compute local volatility via the Dupire formula for a single maturity.

    Applies the Dupire (1994) formula in the strike dimension:

    .. math::

        \\sigma_{LV}^2(K) =
        \\frac{2\\left(\\partial_T C + (r-d)K\\,\\partial_K C + d\\,C\\right)}
             {K^2\\,\\partial_{KK} C}

    The time derivative :math:`\\partial_T C` is approximated by the
    Black-Scholes theta at each strike.  Strike derivatives are evaluated
    analytically on a cubic-spline interpolant of the price curve.

    Boundary points (first and last) are set to ``np.nan`` because the
    spline derivatives are reliable only in the interior of the domain.

    Parameters
    ----------
    K_arr : np.ndarray
        Strike prices in ascending order.
    C_arr : np.ndarray
        Call prices at each strike.
    T : float
        Time to expiry in years.
    S0 : float
        Current spot price.
    r : float
        Risk-free rate (continuously compounded).
    d : float
        Continuous dividend yield.
    iv_arr : np.ndarray
        Implied volatilities used to compute the BS theta approximation of
        :math:`\\partial_T C`.

    Returns
    -------
    np.ndarray
        Local volatility array aligned with ``K_arr``.  Boundary indices
        are ``np.nan``; interior values are clipped to
        ``[0.0001, sqrt(4.0)]`` for numerical stability.
    """
    K_arr = np.asarray(K_arr, dtype=float)
    C_arr = np.asarray(C_arr, dtype=float)
    iv_arr = np.asarray(iv_arr, dtype=float)

    cs = CubicSpline(K_arr, C_arr)

    dC_dT = bs_theta_call_vec(S0, K_arr, T, r, d, iv_arr)

    dC_dK = cs(K_arr, 1)
    d2C_dK2 = cs(K_arr, 2)

    numerator = 2.0 * (dC_dT + (r - d) * K_arr * dC_dK + d * C_arr)
    denominator = K_arr ** 2 * d2C_dK2

    # Prevent division by near-zero while preserving sign
    denominator = np.where(
        np.abs(denominator) < 1e-10,
        np.sign(denominator + 1e-20) * 1e-10,
        denominator,
    )

    sigma_lv_sq = numerator / denominator
    sigma_lv_sq = np.clip(sigma_lv_sq, 0.0001 ** 2, 4.0)
    sigma_lv = np.sqrt(sigma_lv_sq)

    # Boundary derivatives are unreliable; mark as NaN
    sigma_lv[0] = np.nan
    sigma_lv[-1] = np.nan

    return sigma_lv


def dupire_lv_surface_multi_maturity(
    K_by_T: dict,
    C_by_T: dict,
    T_arr: np.ndarray,
    S0: float,
    r: float,
    d: float,
    iv_by_T: dict,
) -> dict:
    """Compute Dupire local volatility across multiple maturities.

    For the shortest maturity the time derivative :math:`\\partial_T C` is
    approximated by BS theta.  For each subsequent maturity a forward
    finite difference across consecutive maturities is used after
    interpolating the earlier price curve onto the current strike grid:

    .. math::

        \\partial_T C(K, T_i) \\approx
        \\frac{C(K, T_i) - C(K, T_{i-1})}{T_i - T_{i-1}}

    Parameters
    ----------
    K_by_T : dict
        Mapping ``{T: K_array}`` of strike grids (ascending).
    C_by_T : dict
        Mapping ``{T: C_array}`` of call price arrays.
    T_arr : np.ndarray
        Maturities to process; sorted ascending on entry.
    S0 : float
        Spot price.
    r : float
        Risk-free rate.
    d : float
        Continuous dividend yield.
    iv_by_T : dict
        Mapping ``{T: iv_array}`` of implied volatilities (used only for
        the shortest maturity theta approximation).

    Returns
    -------
    dict
        Mapping ``{T: sigma_lv_array}`` of local volatility arrays, each
        with ``np.nan`` at the first and last index.
    """
    T_arr = np.sort(np.asarray(T_arr, dtype=float))
    results: dict = {}

    for idx, T in enumerate(T_arr):
        K_arr = np.asarray(K_by_T[T], dtype=float)
        C_arr = np.asarray(C_by_T[T], dtype=float)
        iv_arr = np.asarray(iv_by_T[T], dtype=float)

        if idx == 0:
            dC_dT = bs_theta_call_vec(S0, K_arr, T, r, d, iv_arr)
        else:
            T_prev = T_arr[idx - 1]
            K_prev = np.asarray(K_by_T[T_prev], dtype=float)
            C_prev = np.asarray(C_by_T[T_prev], dtype=float)
            cs_prev = CubicSpline(K_prev, C_prev)
            C_prev_at_K = cs_prev(K_arr)
            dC_dT = (C_arr - C_prev_at_K) / (T - T_prev)

        cs = CubicSpline(K_arr, C_arr)
        dC_dK = cs(K_arr, 1)
        d2C_dK2 = cs(K_arr, 2)

        numerator = 2.0 * (dC_dT + (r - d) * K_arr * dC_dK + d * C_arr)
        denominator = K_arr ** 2 * d2C_dK2
        denominator = np.where(
            np.abs(denominator) < 1e-10,
            np.sign(denominator + 1e-20) * 1e-10,
            denominator,
        )

        sigma_lv_sq = np.clip(numerator / denominator, 0.0001 ** 2, 4.0)
        sigma_lv = np.sqrt(sigma_lv_sq)
        sigma_lv[0] = np.nan
        sigma_lv[-1] = np.nan

        results[T] = sigma_lv

    return results


def _fill_boundary_nans(sigma_lv: np.ndarray) -> np.ndarray:
    """Replace boundary NaNs with the nearest interior value (in-place copy)."""
    sigma_lv = sigma_lv.copy()
    nan_mask = np.isnan(sigma_lv)
    if not nan_mask.any():
        return sigma_lv
    valid_idx = np.where(~nan_mask)[0]
    if len(valid_idx) == 0:
        return sigma_lv
    for i in np.where(nan_mask)[0]:
        nearest = valid_idx[np.argmin(np.abs(valid_idx - i))]
        sigma_lv[i] = sigma_lv[nearest]
    return sigma_lv


def calibrate_lv_direct(
    K_arr: np.ndarray,
    C_target: np.ndarray,
    T: float,
    S0: float,
    r: float,
    d: float,
    iv_arr: np.ndarray,
    lv_bounds: Tuple[float, float] = (0.001, 2.0),
) -> Tuple[np.ndarray, float]:
    """Dupire LV calibration via the direct formula with bound clipping.

    Computes local volatility using :func:`dupire_lv_from_prices`, fills
    boundary ``np.nan`` values from the nearest interior point, then clips
    the result to ``lv_bounds``.

    .. note::
        Repricing is performed by treating each local vol as a flat
        Black-Scholes volatility at the corresponding strike.  For a single
        maturity this is consistent with the Dupire construction (the LV
        equals the BS vol at each strike when dC/dT is exact), but it
        remains an approximation in practice.

    Parameters
    ----------
    K_arr : np.ndarray
        Strike prices.
    C_target : np.ndarray
        Market call prices to calibrate against.
    T : float
        Time to expiry.
    S0 : float
        Spot price.
    r : float
        Risk-free rate.
    d : float
        Continuous dividend yield.
    iv_arr : np.ndarray
        Implied volatilities used to approximate :math:`\\partial_T C`.
    lv_bounds : tuple of float
        ``(lower, upper)`` hard bounds for the local volatility surface.

    Returns
    -------
    sigma_LV : np.ndarray
        Calibrated local volatility, one value per strike.
    calibration_error : float
        Mean absolute relative pricing error
        ``mean(|C_model - C_target| / C_target)``.
    """
    K_arr = np.asarray(K_arr, dtype=float)
    C_target = np.asarray(C_target, dtype=float)
    iv_arr = np.asarray(iv_arr, dtype=float)

    sigma_lv = dupire_lv_from_prices(K_arr, C_target, T, S0, r, d, iv_arr)
    sigma_lv = _fill_boundary_nans(sigma_lv)
    sigma_lv = np.clip(sigma_lv, lv_bounds[0], lv_bounds[1])

    C_model = bs_call_price_vec(S0, K_arr, T, r, d, sigma_lv)
    with np.errstate(invalid='ignore', divide='ignore'):
        rel_err = np.where(C_target > 0, np.abs(C_model - C_target) / C_target, 0.0)
    calibration_error = float(np.mean(rel_err))

    return sigma_lv, calibration_error


def calibrate_lv_regularized(
    K_arr: np.ndarray,
    C_target: np.ndarray,
    T: float,
    S0: float,
    r: float,
    d: float,
    iv_arr: np.ndarray,
    lam: float = 1e-5,
    lv_bounds: Tuple[float, float] = (0.001, 2.0),
) -> Tuple[np.ndarray, float]:
    """Calibrate local volatility with Tikhonov regularization.

    Minimises:

    .. math::

        \\mathcal{L}(\\boldsymbol{\\sigma}) =
        \\sum_i \\bigl(C_{BS}(K_i, \\sigma_i) - C^*_i\\bigr)^2
        + \\lambda \\sum_i
          \\bigl(\\sigma_{i+1} - 2\\sigma_i + \\sigma_{i-1}\\bigr)^2

    Initialisation uses the direct Dupire estimate from
    :func:`calibrate_lv_direct`.  Optimisation is carried out with
    L-BFGS-B subject to ``lv_bounds`` on each element.

    Parameters
    ----------
    K_arr : np.ndarray
        Strike prices.
    C_target : np.ndarray
        Market call prices.
    T : float
        Time to expiry.
    S0 : float
        Spot price.
    r : float
        Risk-free rate.
    d : float
        Continuous dividend yield.
    iv_arr : np.ndarray
        Implied volatilities used for warm-start initialisation.
    lam : float
        Tikhonov regularization weight (default 1e-5).
    lv_bounds : tuple of float
        ``(lower, upper)`` box bounds for each LV parameter.

    Returns
    -------
    sigma_LV : np.ndarray
        Regularized local volatility array.
    calibration_error : float
        Mean absolute relative pricing error after optimisation.
    """
    K_arr = np.asarray(K_arr, dtype=float)
    C_target = np.asarray(C_target, dtype=float)
    n = len(K_arr)

    sigma_init, _ = calibrate_lv_direct(K_arr, C_target, T, S0, r, d, iv_arr, lv_bounds)

    # Pre-compute the regularisation matrix D₂ᵀD₂ (n × n, banded)
    # where D₂ is the (n-2) × n second-difference operator.
    # This allows a pure numpy gradient: ∂_σ λ‖D₂σ‖² = 2λ D₂ᵀD₂σ
    if n >= 3:
        D2tD2 = np.zeros((n, n), dtype=float)
        for j in range(n - 2):
            # row j of D₂ affects σ[j], σ[j+1], σ[j+2] with weights +1,−2,+1
            for di, wi in enumerate([1, -2, 1]):
                for dj, wj in enumerate([1, -2, 1]):
                    D2tD2[j + di, j + dj] += wi * wj
    else:
        D2tD2 = np.zeros((n, n), dtype=float)

    def objective_and_grad(sigma_vec: np.ndarray) -> Tuple[float, np.ndarray]:
        """Vectorised pricing loss + Tikhonov reg with analytical gradient."""
        C_model = bs_call_price_vec(S0, K_arr, T, r, d, sigma_vec)
        residual = C_model - C_target                       # (n,)
        pricing_loss = float(np.dot(residual, residual))

        reg_loss = float(lam * sigma_vec @ D2tD2 @ sigma_vec) if n >= 3 else 0.0

        # Analytical gradient
        vega = bs_vega_vec(S0, K_arr, T, r, d, sigma_vec)   # (n,)
        grad_price = 2.0 * residual * vega                  # (n,)
        grad_reg = (2.0 * lam * D2tD2 @ sigma_vec) if n >= 3 else np.zeros(n)

        return pricing_loss + reg_loss, grad_price + grad_reg

    result = minimize(
        objective_and_grad,
        sigma_init,
        method='L-BFGS-B',
        jac=True,
        bounds=[lv_bounds] * n,
        options={'maxiter': 300, 'ftol': 1e-9, 'gtol': 1e-7},
    )

    sigma_lv = result.x
    C_model = bs_call_price_vec(S0, K_arr, T, r, d, sigma_lv)
    with np.errstate(invalid='ignore', divide='ignore'):
        rel_err = np.where(C_target > 0, np.abs(C_model - C_target) / C_target, 0.0)
    calibration_error = float(np.mean(rel_err))

    return sigma_lv, calibration_error


def reprice_to_iv(
    sigma_LV: np.ndarray,
    K_arr: np.ndarray,
    T: float,
    S0: float,
    r: float,
    d: float,
) -> np.ndarray:
    """Reprice at local volatilities and invert to implied volatilities.

    For each strike, computes
    :math:`C_i = C_{BS}(S_0, K_i, T, r, d, \\sigma_{LV,i})` and then
    inverts each model price to its Black-Scholes implied volatility via
    :func:`~src.black_scholes.implied_vol_from_price`.

    Parameters
    ----------
    sigma_LV : np.ndarray
        Local volatility at each strike.
    K_arr : np.ndarray
        Strike prices.
    T : float
        Time to expiry.
    S0 : float
        Spot price.
    r : float
        Risk-free rate.
    d : float
        Continuous dividend yield.

    Returns
    -------
    np.ndarray
        Implied volatility array recovered from model prices.  Elements
        where inversion fails are set to ``np.nan``.
    """
    sigma_LV = np.asarray(sigma_LV, dtype=float)
    K_arr = np.asarray(K_arr, dtype=float)

    model_ivs = np.empty_like(sigma_LV)
    for i in range(len(K_arr)):
        C_model = bs_call_price(S0, K_arr[i], T, r, d, sigma_LV[i])
        try:
            model_ivs[i] = implied_vol_from_price(C_model, S0, K_arr[i], T, r, d)
        except Exception:
            model_ivs[i] = np.nan
    return model_ivs
