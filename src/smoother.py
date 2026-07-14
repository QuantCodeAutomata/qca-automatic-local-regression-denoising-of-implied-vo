"""
smoother.py — Stage 1 IV denoising pipeline.

Applies local polynomial regression with ACMSE-based bandwidth and order
selection to smooth a single implied-volatility smile slice or an entire
surface maturity by maturity.
"""

import numpy as np
from typing import Optional, Tuple, Dict
import yaml
from src.acmse import iterative_ph_selection
from src.local_poly import local_poly_predict


def smooth_iv_slice(
    strikes: np.ndarray,
    ivs: np.ndarray,
    volumes: Optional[np.ndarray] = None,
    eval_strikes: Optional[np.ndarray] = None,
    kernel_name: str = 'epanechnikov',
    p_candidates: list = None,
    bandwidth_fracs: np.ndarray = None,
    p_bar: int = 2,
    p0: int = 2,
    max_iter: int = 20,
    tol: float = 1e-6,
    variance_model: str = 'heteroscedastic',
    min_eff_n: int = 2,
) -> Dict:
    """Smooth a single IV smile slice using local polynomial regression.

    Bandwidth candidates are derived from ``bandwidth_fracs`` (fractions of
    the observed strike range) and passed together with ``p_candidates`` to
    :func:`~src.acmse.iterative_ph_selection`.  The selected ``(p_opt,
    h_opt)`` pair is then used to evaluate the smoother at ``eval_strikes``
    via :func:`~src.local_poly.local_poly_predict`.

    Parameters
    ----------
    strikes : np.ndarray
        Observed strike prices.
    ivs : np.ndarray
        Observed implied volatilities corresponding to ``strikes``.
    volumes : np.ndarray, optional
        Option volumes used as regression weights.  Equal weights are
        applied when *None*.
    eval_strikes : np.ndarray, optional
        Strike grid on which to evaluate the smoother.  Defaults to
        ``strikes``.
    kernel_name : str
        Kernel function name forwarded to the local polynomial routines
        (default ``'epanechnikov'``).
    p_candidates : list of int, optional
        Polynomial orders evaluated during ACMSE selection
        (default ``[1, 2, 3, 4]``).
    bandwidth_fracs : np.ndarray, optional
        Bandwidth candidates as fractions of the strike range.  Defaults to
        ``np.linspace(0.05, 0.5, 20)``.
    p_bar : int
        Pilot polynomial order used inside
        :func:`~src.acmse.iterative_ph_selection` (default 2).
    p0 : int
        Initial polynomial order for the iterative loop (default 2).
    max_iter : int
        Maximum iterations for bandwidth/order selection (default 20).
    tol : float
        Convergence tolerance for the iterative selection (default 1e-6).
    variance_model : str
        Variance model for heteroscedastic weighting
        (default ``'heteroscedastic'``).
    min_eff_n : int
        Minimum effective observations required inside a bandwidth window
        (default 3).

    Returns
    -------
    dict
        ``'iv_smooth'``    – smoothed IV array at ``eval_strikes``
        ``'p_opt'``        – selected polynomial order
        ``'h_opt'``        – selected bandwidth in strike units
        ``'eval_strikes'`` – strike grid used for evaluation
        ``'info'``         – auxiliary dict (h_candidates, p_candidates,
                             bandwidth_fracs, strike_range)
    """
    strikes = np.asarray(strikes, dtype=float)
    ivs = np.asarray(ivs, dtype=float)

    if volumes is None:
        volumes = np.ones_like(strikes)
    else:
        volumes = np.asarray(volumes, dtype=float)

    if eval_strikes is None:
        eval_strikes = strikes.copy()
    else:
        eval_strikes = np.asarray(eval_strikes, dtype=float)

    if p_candidates is None:
        p_candidates = [1, 2, 3, 4]

    if bandwidth_fracs is None:
        bandwidth_fracs = np.linspace(0.05, 0.5, 20)

    strike_range = float(strikes.max() - strikes.min())
    h_candidates = bandwidth_fracs * strike_range

    # Floor: each bandwidth must span ≥3 median strike spacings so that
    # even edge points accumulate sufficient effective sample size.
    if len(strikes) > 1:
        spacing = float(np.median(np.diff(np.sort(strikes))))
        h_floor = 3.0 * spacing
        h_candidates = np.unique(np.maximum(h_candidates, h_floor))

    p_opt, h_opt, sel_info = iterative_ph_selection(
        x_data=strikes,
        y_data=ivs,
        weights=volumes,
        kernel_name=kernel_name,
        p_candidates=p_candidates,
        h_grid=h_candidates,
        p_bar=p_bar,
        p0=p0,
        max_iter=max_iter,
        tol=tol,
        variance_model=variance_model,
        min_eff_n=min_eff_n,
    )

    iv_smooth = local_poly_predict(
        x_data=strikes,
        y_data=ivs,
        eval_points=eval_strikes,
        p=p_opt,
        h=h_opt,
        kernel_name=kernel_name,
        min_eff_n=min_eff_n,
    )

    # Fill any residual NaN edge values by linear interpolation from
    # successfully fitted interior points.
    nan_mask = np.isnan(iv_smooth)
    if nan_mask.any() and (~nan_mask).sum() >= 2:
        iv_smooth[nan_mask] = np.interp(
            eval_strikes[nan_mask],
            eval_strikes[~nan_mask],
            iv_smooth[~nan_mask],
        )

    info = {
        'h_candidates': h_candidates,
        'p_candidates': p_candidates,
        'bandwidth_fracs': bandwidth_fracs,
        'strike_range': strike_range,
        'selection_info': sel_info,
    }

    return {
        'iv_smooth': iv_smooth,
        'p_opt': p_opt,
        'h_opt': float(h_opt),
        'eval_strikes': eval_strikes,
        'info': info,
    }


def smooth_iv_surface(
    strikes_by_mat: Dict[float, np.ndarray],
    ivs_by_mat: Dict[float, np.ndarray],
    volumes_by_mat: Optional[Dict[float, np.ndarray]] = None,
    **kwargs,
) -> Dict[float, Dict]:
    """Smooth an entire IV surface slice by slice.

    Applies :func:`smooth_iv_slice` independently to each maturity key
    present in ``strikes_by_mat``.  All ``**kwargs`` are forwarded
    unchanged to :func:`smooth_iv_slice`.

    Parameters
    ----------
    strikes_by_mat : dict
        Mapping ``{maturity: strikes_array}``.
    ivs_by_mat : dict
        Mapping ``{maturity: ivs_array}``.
    volumes_by_mat : dict, optional
        Mapping ``{maturity: volumes_array}``.  Equal weights are used for
        any maturity not present in this dict or when *None*.
    **kwargs
        Additional keyword arguments forwarded to :func:`smooth_iv_slice`.

    Returns
    -------
    dict
        Mapping ``{maturity: smooth_iv_slice_result_dict}``.
    """
    results: Dict[float, Dict] = {}
    for mat, strikes in strikes_by_mat.items():
        ivs = ivs_by_mat[mat]
        volumes = None if volumes_by_mat is None else volumes_by_mat.get(mat)
        results[mat] = smooth_iv_slice(
            strikes=strikes,
            ivs=ivs,
            volumes=volumes,
            **kwargs,
        )
    return results
