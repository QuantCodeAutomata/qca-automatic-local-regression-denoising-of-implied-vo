"""
svi_model.py – Gatheral (2004) raw SVI parameterization.

w(k) = a + b * (rho*(k-m) + sqrt((k-m)^2 + sigma_svi^2))

k = log(K/F) is log-moneyness, F = S0 * exp((r-d)*T)
w(k) is the total implied variance: w = sigma_IV^2 * T
"""

import numpy as np


def svi_total_variance(
    k: np.ndarray,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma_svi: float,
) -> np.ndarray:
    """Compute total implied variance w(k) under the raw SVI parameterization.

    Parameters
    ----------
    k : np.ndarray
        Log-moneyness grid, k = log(K/F).
    a : float
        Vertical translation; controls the overall variance level.
    b : float
        Slope; must be >= 0.
    rho : float
        Correlation parameter; must satisfy |rho| < 1.
    m : float
        Horizontal translation (ATM shift).
    sigma_svi : float
        Smoothness of the smile at the money; sigma_svi > 0.

    Returns
    -------
    np.ndarray
        w(k) = a + b*(rho*(k-m) + sqrt((k-m)^2 + sigma_svi^2))
    """
    k = np.asarray(k, dtype=float)
    xi = k - m
    return a + b * (rho * xi + np.sqrt(xi**2 + sigma_svi**2))


def svi_implied_vol(
    k: np.ndarray,
    T: float,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma_svi: float,
) -> np.ndarray:
    """Compute implied volatility from the SVI total-variance slice.

    Parameters
    ----------
    k : np.ndarray
        Log-moneyness grid.
    T : float
        Time to expiry (years); must be > 0.
    a, b, rho, m, sigma_svi : float
        SVI parameters (see svi_total_variance).

    Returns
    -------
    np.ndarray
        sigma_IV(k) = sqrt(w(k) / T).

    Raises
    ------
    AssertionError
        If any element of w(k) is negative.
    """
    w = svi_total_variance(k, a, b, rho, m, sigma_svi)
    assert np.all(w >= 0), "SVI total variance w(k) must be non-negative."
    return np.sqrt(w / T)


def generate_synthetic_iv_slice(
    S0: float,
    T: float,
    r: float,
    d: float,
    n_strikes: int,
    k_min: float,
    k_max: float,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma_svi: float,
    noise_std: float = 0.0,
    seed: int = None,
) -> tuple:
    """Generate a synthetic implied-volatility slice from an SVI smile.

    Parameters
    ----------
    S0 : float
        Current spot price.
    T : float
        Time to expiry (years).
    r : float
        Risk-free rate (continuously compounded).
    d : float
        Continuous dividend yield.
    n_strikes : int
        Number of strike grid points.
    k_min, k_max : float
        Log-moneyness range for the grid.
    a, b, rho, m, sigma_svi : float
        SVI parameters.
    noise_std : float, optional
        Standard deviation of i.i.d. Gaussian noise added to iv_ideal.
        No noise is added when noise_std <= 0.
    seed : int or None, optional
        Random seed for reproducibility.

    Returns
    -------
    tuple
        (K_grid, F, k_grid, iv_ideal, iv_noisy)
        K_grid  : np.ndarray – strike prices
        F       : float      – forward price S0*exp((r-d)*T)
        k_grid  : np.ndarray – log-moneyness grid
        iv_ideal: np.ndarray – noise-free SVI implied vols
        iv_noisy: np.ndarray – iv_ideal + Gaussian noise (same as iv_ideal if noise_std<=0)
    """
    F = S0 * np.exp((r - d) * T)
    k_grid = np.linspace(k_min, k_max, n_strikes)
    K_grid = F * np.exp(k_grid)
    iv_ideal = svi_implied_vol(k_grid, T, a, b, rho, m, sigma_svi)

    if noise_std > 0:
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, noise_std, size=n_strikes)
        iv_noisy = iv_ideal + noise
    else:
        iv_noisy = iv_ideal.copy()

    return K_grid, F, k_grid, iv_ideal, iv_noisy


def check_svi_no_butterfly_arbitrage(
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma_svi: float,
) -> bool:
    """Check standard no-butterfly-arbitrage conditions for raw SVI parameters.

    The sufficient conditions are:
      1. b >= 0
      2. |rho| < 1
      3. a + b * sigma_svi * sqrt(1 - rho^2) >= 0   (w_min >= 0)

    The third condition ensures that the global minimum of w(k), which equals
    a + b*sigma_svi*sqrt(1-rho^2), is non-negative.

    Parameters
    ----------
    a, b, rho, m, sigma_svi : float
        SVI parameters (m is unused but included for a consistent signature).

    Returns
    -------
    bool
        True if all three conditions are satisfied.
    """
    cond1 = b >= 0.0
    cond2 = abs(rho) < 1.0
    cond3 = a + b * sigma_svi * np.sqrt(1.0 - rho**2) >= 0.0
    return bool(cond1 and cond2 and cond3)
