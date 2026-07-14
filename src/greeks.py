"""
greeks.py — Greek computation via finite differences.

All Greeks are estimated using central finite differences with a relative
bump size ``dS = bump_frac * S``.  The combined :func:`compute_delta_gamma`
function evaluates the pricing model only three times, making it efficient
when reusing both Greeks.
"""

import numpy as np
from typing import Callable, Dict, List, Tuple


def compute_delta(
    pricing_func: Callable[[float], float],
    S: float,
    bump_frac: float = 0.001,
) -> float:
    """Estimate option delta via central finite differences.

    .. math::

        \\Delta \\approx
        \\frac{V(S + dS) - V(S - dS)}{2\\,dS},
        \\qquad dS = h \\cdot S

    Parameters
    ----------
    pricing_func : callable
        Pricing function ``V(S') -> price`` for the instrument.
    S : float
        Current spot price at which delta is evaluated.
    bump_frac : float
        Relative bump size ``h`` (default 0.001).

    Returns
    -------
    float
        Central-difference estimate of delta.
    """
    dS = bump_frac * S
    return (pricing_func(S + dS) - pricing_func(S - dS)) / (2.0 * dS)


def compute_gamma(
    pricing_func: Callable[[float], float],
    S: float,
    bump_frac: float = 0.001,
) -> float:
    """Estimate option gamma via central finite differences.

    .. math::

        \\Gamma \\approx
        \\frac{V(S + dS) - 2\\,V(S) + V(S - dS)}{dS^2},
        \\qquad dS = h \\cdot S

    Parameters
    ----------
    pricing_func : callable
        Pricing function ``V(S') -> price``.
    S : float
        Current spot price.
    bump_frac : float
        Relative bump size (default 0.001).

    Returns
    -------
    float
        Central-difference estimate of gamma.
    """
    dS = bump_frac * S
    V_up = pricing_func(S + dS)
    V_mid = pricing_func(S)
    V_dn = pricing_func(S - dS)
    return (V_up - 2.0 * V_mid + V_dn) / (dS ** 2)


def compute_delta_gamma(
    pricing_func: Callable[[float], float],
    S: float,
    bump_frac: float = 0.001,
) -> Tuple[float, float]:
    """Compute delta and gamma together using exactly three pricing calls.

    Evaluates ``V(S - dS)``, ``V(S)``, and ``V(S + dS)`` once and derives
    both Greeks from the same triple, avoiding redundant model evaluations.

    Parameters
    ----------
    pricing_func : callable
        Pricing function ``V(S') -> price``.
    S : float
        Current spot price.
    bump_frac : float
        Relative bump size (default 0.001).

    Returns
    -------
    delta : float
        Central-difference delta estimate.
    gamma : float
        Central-difference gamma estimate.
    """
    dS = bump_frac * S
    V_dn = pricing_func(S - dS)
    V_mid = pricing_func(S)
    V_up = pricing_func(S + dS)
    delta = (V_up - V_dn) / (2.0 * dS)
    gamma = (V_up - 2.0 * V_mid + V_dn) / (dS ** 2)
    return delta, gamma


def sweep_greeks(
    S_grid: np.ndarray,
    pricing_func_factory: Callable[[float], Callable[[float], float]],
    bump_frac: float = 0.001,
) -> Dict:
    """Sweep delta and gamma over a spot grid.

    For each spot level ``S`` in ``S_grid``, a fresh pricing function is
    constructed via ``pricing_func_factory(S)`` and both Greeks are
    estimated with :func:`compute_delta_gamma`.

    The factory pattern allows the pricing function to depend on the current
    spot level (e.g. for path-dependent instruments where the payoff or
    model parameters vary with ``S``).

    Parameters
    ----------
    S_grid : np.ndarray
        Array of spot levels at which to compute Greeks.
    pricing_func_factory : callable
        ``pricing_func_factory(S) -> pricing_func`` where the returned
        ``pricing_func(S') -> price`` prices the instrument when spot is
        ``S'``.
    bump_frac : float
        Relative bump size forwarded to :func:`compute_delta_gamma`
        (default 0.001).

    Returns
    -------
    dict
        ``'S'``     – copy of ``S_grid``
        ``'delta'`` – delta array aligned with ``S_grid``
        ``'gamma'`` – gamma array aligned with ``S_grid``
    """
    S_grid = np.asarray(S_grid, dtype=float)
    deltas = np.empty_like(S_grid)
    gammas = np.empty_like(S_grid)

    for i, S in enumerate(S_grid):
        pf = pricing_func_factory(S)
        deltas[i], gammas[i] = compute_delta_gamma(pf, S, bump_frac)

    return {'S': S_grid.copy(), 'delta': deltas, 'gamma': gammas}
