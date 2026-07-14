"""
monte_carlo.py — Monte Carlo pricing under local volatility.

Provides Euler-Maruyama path simulation with antithetic variates and
pricing routines for European and arithmetic-average Asian call options.
A helper constructs a time-constant local volatility callable from a
calibrated 1-D LV curve.
"""

import numpy as np
from typing import Optional, Callable, Tuple
from scipy.interpolate import RegularGridInterpolator, CubicSpline


def simulate_local_vol_paths(
    S0: float,
    T: float,
    r: float,
    d: float,
    sigma_lv_func: Callable[[float, float], float],
    n_paths: int = 10000,
    n_steps: int = 252,
    seed: int = 42,
    antithetic: bool = True,
) -> np.ndarray:
    """Simulate stock price paths under a local volatility model.

    Uses the log-Euler (Euler-Maruyama in log space) discretisation:

    .. math::

        \\log S_{t+dt} = \\log S_t
        + \\left(r - d - \\tfrac{1}{2}\\sigma_{LV}^2\\right)dt
        + \\sigma_{LV}\\sqrt{dt}\\,Z

    where :math:`\\sigma_{LV} = \\sigma_{LV}(t, S_t)` is evaluated at the
    current time and spot.

    When ``antithetic=True``, ``n_paths // 2`` base Brownian increments are
    drawn; each base path is paired with its sign-reflected antithetic path.
    The returned array contains ``2 * (n_paths // 2)`` paths.

    Parameters
    ----------
    S0 : float
        Initial spot price.
    T : float
        Simulation horizon in years.
    r : float
        Risk-free rate (continuously compounded).
    d : float
        Continuous dividend yield.
    sigma_lv_func : callable
        Local volatility function with signature
        ``sigma_lv_func(t: float, S: float) -> float``.
    n_paths : int
        Total number of paths (default 10 000).
    n_steps : int
        Number of equally spaced time steps (default 252).
    seed : int
        Random seed for reproducibility (default 42).
    antithetic : bool
        Whether to use antithetic variates (default True).

    Returns
    -------
    np.ndarray
        Path array of shape ``(n_paths, n_steps + 1)`` where column 0 is
        ``S0`` for all paths.
    """
    dt = T / n_steps
    rng = np.random.default_rng(seed)

    if antithetic:
        half = n_paths // 2
        Z_base = rng.standard_normal((half, n_steps))
        Z = np.concatenate([Z_base, -Z_base], axis=0)
    else:
        Z = rng.standard_normal((n_paths, n_steps))

    actual_paths = Z.shape[0]
    paths = np.empty((actual_paths, n_steps + 1))
    paths[:, 0] = S0

    t_grid = np.linspace(0.0, T, n_steps + 1)
    _sigma_vec = np.vectorize(sigma_lv_func)

    for step in range(n_steps):
        t = t_grid[step]
        S_cur = paths[:, step]
        sigma = _sigma_vec(t, S_cur)
        log_S_next = (
            np.log(S_cur)
            + (r - d - 0.5 * sigma ** 2) * dt
            + sigma * np.sqrt(dt) * Z[:, step]
        )
        paths[:, step + 1] = np.exp(log_S_next)

    return paths


def price_european_call_mc(
    S0: float,
    K: float,
    T: float,
    r: float,
    d: float,
    sigma_lv_func: Callable,
    n_paths: int = 10000,
    n_steps: int = 252,
    seed: int = 42,
) -> float:
    """Price a European call option via Monte Carlo under local volatility.

    Estimates:

    .. math::

        C = e^{-rT}\\,\\mathbb{E}\\bigl[\\max(S_T - K,\\,0)\\bigr]

    Parameters
    ----------
    S0 : float
        Spot price.
    K : float
        Strike price.
    T : float
        Time to expiry in years.
    r : float
        Risk-free rate.
    d : float
        Continuous dividend yield.
    sigma_lv_func : callable
        Local volatility function ``sigma_lv_func(t, S) -> float``.
    n_paths : int
        Number of simulated paths (default 10 000).
    n_steps : int
        Number of time steps per path (default 252).
    seed : int
        Random seed (default 42).

    Returns
    -------
    float
        Discounted expected payoff.
    """
    paths = simulate_local_vol_paths(
        S0=S0, T=T, r=r, d=d,
        sigma_lv_func=sigma_lv_func,
        n_paths=n_paths, n_steps=n_steps,
        seed=seed, antithetic=True,
    )
    payoffs = np.maximum(paths[:, -1] - K, 0.0)
    return float(np.exp(-r * T) * np.mean(payoffs))


def price_asian_call_mc(
    S0: float,
    K: float,
    T: float,
    r: float,
    d: float,
    sigma_lv_func: Callable,
    M: int = 12,
    n_paths: int = 10000,
    n_steps: int = 252,
    seed: int = 42,
) -> float:
    """Price an arithmetic-average Asian call via Monte Carlo.

    The payoff is:

    .. math::

        \\max\\!\\left(\\frac{1}{M}\\sum_{i=1}^{M} S_{t_i} - K,\\, 0\\right)

    with monitoring dates :math:`t_i = iT/M` for :math:`i = 1, \\ldots, M`.
    Each monitoring date is mapped to the nearest simulated step index
    ``round(i * n_steps / M)``.

    Parameters
    ----------
    S0 : float
        Spot price.
    K : float
        Strike price.
    T : float
        Time to expiry in years.
    r : float
        Risk-free rate.
    d : float
        Continuous dividend yield.
    sigma_lv_func : callable
        Local volatility function ``sigma_lv_func(t, S) -> float``.
    M : int
        Number of equally spaced averaging dates (default 12).
    n_paths : int
        Number of simulated paths (default 10 000).
    n_steps : int
        Total simulation steps; should be divisible by ``M`` for exact
        alignment of monitoring dates (default 252).
    seed : int
        Random seed (default 42).

    Returns
    -------
    float
        Discounted expected payoff.
    """
    paths = simulate_local_vol_paths(
        S0=S0, T=T, r=r, d=d,
        sigma_lv_func=sigma_lv_func,
        n_paths=n_paths, n_steps=n_steps,
        seed=seed, antithetic=True,
    )

    monitor_idx = [min(round(i * n_steps / M), n_steps) for i in range(1, M + 1)]
    avg_S = np.mean(paths[:, monitor_idx], axis=1)
    payoffs = np.maximum(avg_S - K, 0.0)
    return float(np.exp(-r * T) * np.mean(payoffs))


def make_lv_interpolator(
    K_arr: np.ndarray,
    sigma_lv: np.ndarray,
    T: float,
    lv_bounds: Tuple[float, float] = (0.001, 2.0),
) -> Callable:
    """Build a time-constant local volatility callable from a 1-D LV curve.

    Constructs a :class:`~scipy.interpolate.CubicSpline` over the provided
    strike grid with ``extrapolate=False``.  Queries outside the domain are
    clamped to the LV value at the nearest boundary strike.  All returned
    values are clipped to ``lv_bounds``.

    Parameters
    ----------
    K_arr : np.ndarray
        Strike prices in ascending order.  Must not contain ``np.nan``.
    sigma_lv : np.ndarray
        Local volatilities aligned with ``K_arr``.  ``np.nan`` entries are
        filled by linear interpolation from the nearest valid neighbours
        before the spline is fitted.
    T : float
        Maturity for which the curve was calibrated.  Stored for reference
        but not used inside the returned callable (time-constant surface).
    lv_bounds : tuple of float
        Hard ``(lower, upper)`` clip bounds applied to every returned value.

    Returns
    -------
    callable
        Function ``(t: float, S: float) -> float`` returning the local
        volatility at spot ``S`` (``t`` is accepted but ignored).
    """
    K_arr = np.asarray(K_arr, dtype=float)
    sigma_lv = np.asarray(sigma_lv, dtype=float)

    # Fill any NaN values via linear interpolation from valid neighbours
    nan_mask = np.isnan(sigma_lv)
    if nan_mask.any():
        valid_x = K_arr[~nan_mask]
        valid_y = sigma_lv[~nan_mask]
        sigma_lv = np.interp(K_arr, valid_x, valid_y)

    sigma_lv = np.clip(sigma_lv, lv_bounds[0], lv_bounds[1])

    spline = CubicSpline(K_arr, sigma_lv, extrapolate=False)
    K_lo, K_hi = float(K_arr[0]), float(K_arr[-1])
    lv_lo = float(np.clip(sigma_lv[0], lv_bounds[0], lv_bounds[1]))
    lv_hi = float(np.clip(sigma_lv[-1], lv_bounds[0], lv_bounds[1]))

    def lv_func(t: float, S: float) -> float:
        """Return local volatility at spot ``S`` (time-constant)."""
        if S <= K_lo:
            return lv_lo
        if S >= K_hi:
            return lv_hi
        val = float(spline(S))
        return float(np.clip(val, lv_bounds[0], lv_bounds[1]))

    return lv_func
