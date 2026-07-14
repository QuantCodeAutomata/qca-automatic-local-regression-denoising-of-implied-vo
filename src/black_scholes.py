"""
black_scholes.py – Black-Scholes-Merton option pricing with continuous dividends.

Conventions
-----------
S   : current spot price
K   : strike price
T   : time to expiry in years
r   : continuously compounded risk-free rate
d   : continuous dividend yield
sigma : annualised implied / local volatility
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_d1(S: float, K: float, T: float, r: float, d: float, sigma: float) -> float:
    """Compute d1 in the Black-Scholes-Merton formula.

    d1 = [log(S/K) + (r - d + sigma^2/2)*T] / (sigma*sqrt(T))
    """
    return (np.log(S / K) + (r - d + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def bs_d2(S: float, K: float, T: float, r: float, d: float, sigma: float) -> float:
    """Compute d2 = d1 - sigma*sqrt(T) in the Black-Scholes-Merton formula."""
    return bs_d1(S, K, T, r, d, sigma) - sigma * np.sqrt(T)


def bs_call_price(
    S: float, K: float, T: float, r: float, d: float, sigma: float
) -> float:
    """Black-Scholes-Merton European call price with continuous dividend yield.

    C = S*exp(-d*T)*N(d1) - K*exp(-r*T)*N(d2)
    """
    d1 = bs_d1(S, K, T, r, d, sigma)
    d2 = d1 - sigma * np.sqrt(T)
    return S * np.exp(-d * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def bs_put_price(
    S: float, K: float, T: float, r: float, d: float, sigma: float
) -> float:
    """Black-Scholes-Merton European put price with continuous dividend yield.

    P = K*exp(-r*T)*N(-d2) - S*exp(-d*T)*N(-d1)
    (derived from put-call parity)
    """
    d1 = bs_d1(S, K, T, r, d, sigma)
    d2 = d1 - sigma * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-d * T) * norm.cdf(-d1)


def bs_vega(
    S: float, K: float, T: float, r: float, d: float, sigma: float
) -> float:
    """Black-Scholes-Merton vega: dC/d(sigma) = dP/d(sigma).

    vega = S * exp(-d*T) * sqrt(T) * phi(d1)
    where phi is the standard normal PDF.
    """
    d1 = bs_d1(S, K, T, r, d, sigma)
    return S * np.exp(-d * T) * np.sqrt(T) * norm.pdf(d1)


def bs_theta_call(
    S: float, K: float, T: float, r: float, d: float, sigma: float
) -> float:
    """dC/dT for a European call – value increases as maturity extends.

    theta = S*exp(-d*T)*phi(d1)*sigma/(2*sqrt(T))
            - r*K*exp(-r*T)*N(d2)
            + d*S*exp(-d*T)*N(d1)

    Returns the positive-convention theta (dC/dT), i.e. -standard_theta_decay.
    """
    d1 = bs_d1(S, K, T, r, d, sigma)
    d2 = d1 - sigma * np.sqrt(T)
    term1 = S * np.exp(-d * T) * norm.pdf(d1) * sigma / (2.0 * np.sqrt(T))
    term2 = r * K * np.exp(-r * T) * norm.cdf(d2)
    term3 = d * S * np.exp(-d * T) * norm.cdf(d1)
    return term1 - term2 + term3


def implied_vol_from_price(
    C_market: float,
    S: float,
    K: float,
    T: float,
    r: float,
    d: float,
    option_type: str = "c",
    tol: float = 1e-8,
) -> float:
    """Invert Black-Scholes price to obtain implied volatility using Brent's method.

    Parameters
    ----------
    C_market : float
        Observed market option price.
    S, K, T, r, d : float
        Spot, strike, expiry, rate, dividend yield.
    option_type : str
        'c' for call, 'p' for put.
    tol : float
        Root-finding tolerance.

    Returns
    -------
    float
        Implied volatility, or np.nan if inversion fails.
    """
    price_fn = bs_call_price if option_type == "c" else bs_put_price

    def objective(sigma: float) -> float:
        return price_fn(S, K, T, r, d, sigma) - C_market

    try:
        return brentq(objective, 1e-6, 5.0, xtol=tol, full_output=False)
    except (ValueError, RuntimeError):
        return np.nan


def bs_theta_call_vec(
    S: float,
    K_arr: np.ndarray,
    T: float,
    r: float,
    d: float,
    sigma_arr: np.ndarray,
) -> np.ndarray:
    """Vectorised dC/dT (positive-convention theta) over strike and vol arrays.

    Parameters
    ----------
    S : float
        Spot price.
    K_arr : np.ndarray
        Strike prices, shape (n,).
    T : float
        Time to expiry.
    r, d : float
        Risk-free rate, dividend yield.
    sigma_arr : np.ndarray
        Volatilities aligned with K_arr.

    Returns
    -------
    np.ndarray
        dC/dT values (positive = price increases with maturity), shape (n,).
    """
    K_arr = np.asarray(K_arr, dtype=float)
    sigma_arr = np.asarray(sigma_arr, dtype=float)
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K_arr) + (r - d + 0.5 * sigma_arr ** 2) * T) / (sigma_arr * sqrtT)
    d2 = d1 - sigma_arr * sqrtT
    term1 = S * np.exp(-d * T) * norm.pdf(d1) * sigma_arr / (2.0 * sqrtT)
    term2 = r * K_arr * np.exp(-r * T) * norm.cdf(d2)
    term3 = d * S * np.exp(-d * T) * norm.cdf(d1)
    return term1 - term2 + term3


def bs_call_price_vec(
    S: float,
    K_arr: np.ndarray,
    T: float,
    r: float,
    d: float,
    sigma_arr: np.ndarray,
) -> np.ndarray:
    """Vectorised BSM call price over an array of strikes and volatilities.

    Parameters
    ----------
    S : float
        Spot price (scalar).
    K_arr : np.ndarray
        Strike prices, shape (n,).
    T : float
        Time to expiry in years (scalar).
    r, d : float
        Risk-free rate and dividend yield (scalars).
    sigma_arr : np.ndarray
        Volatilities aligned with K_arr, shape (n,).

    Returns
    -------
    np.ndarray
        Call prices, shape (n,).
    """
    K_arr = np.asarray(K_arr, dtype=float)
    sigma_arr = np.asarray(sigma_arr, dtype=float)
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K_arr) + (r - d + 0.5 * sigma_arr ** 2) * T) / (sigma_arr * sqrtT)
    d2 = d1 - sigma_arr * sqrtT
    return S * np.exp(-d * T) * norm.cdf(d1) - K_arr * np.exp(-r * T) * norm.cdf(d2)


def bs_vega_vec(
    S: float,
    K_arr: np.ndarray,
    T: float,
    r: float,
    d: float,
    sigma_arr: np.ndarray,
) -> np.ndarray:
    """Vectorised BSM vega dC/dσ over an array of strikes and volatilities.

    Parameters
    ----------
    S : float
        Spot price.
    K_arr : np.ndarray
        Strike prices, shape (n,).
    T : float
        Time to expiry.
    r, d : float
        Risk-free rate, dividend yield.
    sigma_arr : np.ndarray
        Volatilities, shape (n,).

    Returns
    -------
    np.ndarray
        Vega values, shape (n,).
    """
    K_arr = np.asarray(K_arr, dtype=float)
    sigma_arr = np.asarray(sigma_arr, dtype=float)
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K_arr) + (r - d + 0.5 * sigma_arr ** 2) * T) / (sigma_arr * sqrtT)
    return S * np.exp(-d * T) * sqrtT * norm.pdf(d1)


def iv_array(
    prices: np.ndarray,
    S: float,
    K_arr: np.ndarray,
    T: float,
    r: float,
    d: float,
    option_type: str = "c",
) -> np.ndarray:
    """Vectorised implied-volatility inversion over a strike array.

    Parameters
    ----------
    prices : np.ndarray
        Market option prices, same length as K_arr.
    S : float
        Current spot price.
    K_arr : np.ndarray
        Strike prices.
    T, r, d : float
        Expiry, risk-free rate, dividend yield.
    option_type : str
        'c' for calls, 'p' for puts.

    Returns
    -------
    np.ndarray
        Implied volatilities; np.nan for strikes where inversion fails.
    """
    prices = np.asarray(prices, dtype=float)
    K_arr = np.asarray(K_arr, dtype=float)
    ivs = np.empty_like(prices)
    for i, (price, K) in enumerate(zip(prices, K_arr)):
        ivs[i] = implied_vol_from_price(price, S, K, T, r, d, option_type)
    return ivs
