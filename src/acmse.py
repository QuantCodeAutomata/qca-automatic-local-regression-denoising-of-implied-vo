"""
acmse.py – ACMSE (Asymptotic Conditional Mean Squared Error) based selection
of polynomial order p and bandwidth h for local polynomial regression.

For a local polynomial of degree p with symmetric kernel K:

  Odd p  : leading bias involves f^(p+1); Bias^2 ≈ (h^2 mu2)^{p+1} [f^(p+1)]^2
  Even p : leading bias is zero (symmetric kernel + even p => odd p+1 moment = 0),
           leading term involves f^(p+2); Bias^2 ≈ (h^2 mu2)^{p+2} [f^(p+2)]^2
  Var    : R(K) * tau^2(x) / (n h g(x))

where
  mu2  = int u^2 K(u) du
  R(K) = int K(u)^2 du
  tau^2(x) = conditional variance at x
  g(x)     = design density at x
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.kernels import get_kernel, kernel_weights
from src.local_poly import local_poly_fit, local_poly_predict, loocv_score


# ---------------------------------------------------------------------------
# Kernel constants
# ---------------------------------------------------------------------------

_KERNEL_MOMENTS: Dict[str, Dict[str, float]] = {
    "epanechnikov": {"mu2": 1.0 / 5.0, "R": 3.0 / 5.0, "mu4": 1.0 / 7.0},
    "quartic":      {"mu2": 1.0 / 7.0, "R": 5.0 / 7.0, "mu4": 1.0 / 21.0},
    # Gaussian: mu2 = 1,  R = 1/(2*sqrt(pi)),  mu4 = 3
    "gaussian":     {"mu2": 1.0, "R": 1.0 / (2.0 * math.sqrt(math.pi)), "mu4": 3.0},
}


def kernel_moments(kernel_name: str) -> Dict[str, float]:
    """Return pre-computed kernel constants for standard kernels.

    Parameters
    ----------
    kernel_name : str
        One of 'epanechnikov', 'quartic', 'gaussian'.

    Returns
    -------
    dict
        Keys: 'mu2' = int u^2 K(u) du,
              'R'   = int K(u)^2 du,
              'mu4' = int u^4 K(u) du.

    Raises
    ------
    KeyError
        If kernel_name is not in the table.
    """
    if kernel_name not in _KERNEL_MOMENTS:
        raise KeyError(
            f"No moment table for kernel '{kernel_name}'. "
            f"Available: {list(_KERNEL_MOMENTS.keys())}"
        )
    return dict(_KERNEL_MOMENTS[kernel_name])


# ---------------------------------------------------------------------------
# Pilot estimator
# ---------------------------------------------------------------------------


def pilot_estimate(
    x_data: np.ndarray,
    y_data: np.ndarray,
    p_bar: int,
    h_grid: np.ndarray,
    kernel_name: str = "epanechnikov",
    min_eff_n: int = 2,
) -> Tuple[float, np.ndarray]:
    """Select a pilot bandwidth h_bar by LOO CV and return pilot residuals.

    Parameters
    ----------
    x_data : np.ndarray, shape (n,)
        Covariate values.
    y_data : np.ndarray, shape (n,)
        Response values.
    p_bar : int
        Pilot polynomial order.
    h_grid : np.ndarray
        Candidate bandwidths to evaluate.
    kernel_name : str
        Kernel name.
    min_eff_n : int
        Minimum effective sample size for valid fits.

    Returns
    -------
    (h_bar, residuals)
        h_bar     : float – best bandwidth (minimises LOO CV score)
        residuals : np.ndarray – y_i - f_hat_pilot(x_i) at each training point
    """
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)

    best_h = float(h_grid[0])
    best_score = np.inf

    for h in h_grid:
        score = loocv_score(x_data, y_data, p_bar, float(h), kernel_name, min_eff_n)
        if score < best_score:
            best_score = score
            best_h = float(h)

    fitted = local_poly_predict(
        x_data, y_data, x_data, p_bar, best_h, kernel_name, min_eff_n
    )
    # Where fit failed, treat residual as 0 to avoid propagating NaN
    residuals = y_data - np.where(np.isfinite(fitted), fitted, y_data)
    return best_h, residuals


# ---------------------------------------------------------------------------
# Variance estimation (Nadaraya-Watson on squared residuals)
# ---------------------------------------------------------------------------


def estimate_variance_nw(
    x_data: np.ndarray,
    residuals: np.ndarray,
    x_eval: np.ndarray,
    h: float,
    kernel_name: str = "epanechnikov",
) -> np.ndarray:
    """Estimate conditional variance tau^2(x) via Nadaraya-Watson on residuals^2.

    tau_hat^2(x) = sum_j K((x_j - x)/h) * eps_j^2 / sum_j K((x_j - x)/h)

    Parameters
    ----------
    x_data : np.ndarray, shape (n,)
        Covariate values of the training points.
    residuals : np.ndarray, shape (n,)
        Pilot residuals eps_i = y_i - f_hat_pilot(x_i).
    x_eval : np.ndarray, shape (m,)
        Evaluation points.
    h : float
        Bandwidth for NW smoother.
    kernel_name : str
        Kernel name.

    Returns
    -------
    np.ndarray, shape (m,)
        tau_hat^2 at each evaluation point; denominator clipped to 1e-10.
    """
    x_data = np.asarray(x_data, dtype=float)
    residuals = np.asarray(residuals, dtype=float)
    x_eval = np.asarray(x_eval, dtype=float)
    kernel_fn = get_kernel(kernel_name)
    eps_sq = residuals**2

    tau2 = np.empty(len(x_eval))
    for i, x in enumerate(x_eval):
        u = (x_data - x) / h
        w = kernel_fn(u)  # unnormalised K(u)
        denom = np.maximum(np.sum(w), 1e-10)
        tau2[i] = np.sum(w * eps_sq) / denom
    return tau2


# ---------------------------------------------------------------------------
# Design density estimation
# ---------------------------------------------------------------------------


def estimate_design_density(
    x_data: np.ndarray,
    weights: np.ndarray,
    x_eval: np.ndarray,
    h: float,
    kernel_name: str = "epanechnikov",
) -> np.ndarray:
    """Estimate the design density g(x) with a weighted kernel density estimator.

    g_hat(x) = sum_i [V_i / h * K((x - x_i) / h)] / sum_i V_i

    Parameters
    ----------
    x_data : np.ndarray, shape (n,)
        Data covariate values.
    weights : np.ndarray, shape (n,)
        Volume / importance weights V_i (use np.ones(n) for equal weighting).
    x_eval : np.ndarray, shape (m,)
        Evaluation points.
    h : float
        KDE bandwidth.
    kernel_name : str
        Kernel name.

    Returns
    -------
    np.ndarray, shape (m,)
        g_hat at each evaluation point, clipped to 1e-10.
    """
    x_data = np.asarray(x_data, dtype=float)
    weights = np.asarray(weights, dtype=float)
    x_eval = np.asarray(x_eval, dtype=float)
    kernel_fn = get_kernel(kernel_name)
    V_total = np.sum(weights)

    g_hat = np.empty(len(x_eval))
    for i, x in enumerate(x_eval):
        u = (x - x_data) / h
        g_hat[i] = np.sum(weights * kernel_fn(u) / h) / V_total
    return np.maximum(g_hat, 1e-10)


def estimate_density_derivative_ratio(
    x_data: np.ndarray,
    weights: np.ndarray,
    x_eval: np.ndarray,
    h: float,
    kernel_name: str = "epanechnikov",
) -> np.ndarray:
    """Estimate g'(x) / g(x) at each evaluation point via finite differences.

    Parameters
    ----------
    x_data : np.ndarray, shape (n,)
        Data covariate values.
    weights : np.ndarray, shape (n,)
        Volume / importance weights V_i.
    x_eval : np.ndarray, shape (m,)
        Evaluation points.
    h : float
        KDE bandwidth used in density estimation.
    kernel_name : str
        Kernel name.

    Returns
    -------
    np.ndarray, shape (m,)
        Estimated g'(x) / g(x) at each evaluation point.
    """
    x_eval = np.asarray(x_eval, dtype=float)
    dx = h * 0.1  # finite-difference step

    g_plus = estimate_design_density(x_data, weights, x_eval + dx, h, kernel_name)
    g_minus = estimate_design_density(x_data, weights, x_eval - dx, h, kernel_name)
    g_centre = estimate_design_density(x_data, weights, x_eval, h, kernel_name)

    g_prime = (g_plus - g_minus) / (2.0 * dx)
    return g_prime / np.maximum(g_centre, 1e-10)


# ---------------------------------------------------------------------------
# Derivative estimation via local polynomial
# ---------------------------------------------------------------------------


def estimate_derivative(
    x_data: np.ndarray,
    y_data: np.ndarray,
    x_eval: np.ndarray,
    order: int,
    h: float,
    kernel_name: str = "epanechnikov",
) -> np.ndarray:
    """Estimate the ``order``-th derivative of the regression function at x_eval.

    Fits a local polynomial of degree ``order`` at each evaluation point and
    extracts the ``order``-th coefficient::

        f^(order)(x0) = alpha[order]

    The factorial-normalised Vandermonde stores column j as (x_i-x0)^j / j!,
    so the WLS solution satisfies alpha[j] = f^(j)(x0) directly (matching the
    Taylor expansion y_i = sum_j f^(j)(x0) * (x_i-x0)^j / j!).

    Parameters
    ----------
    x_data : np.ndarray, shape (n,)
        Covariate values.
    y_data : np.ndarray, shape (n,)
        Response values.
    x_eval : np.ndarray, shape (m,)
        Points at which to evaluate the derivative.
    order : int
        Derivative order; the local polynomial is fitted at this degree.
    h : float
        Bandwidth.
    kernel_name : str
        Kernel name.

    Returns
    -------
    np.ndarray, shape (m,)
        Estimated f^(order)(x) at each evaluation point; 0.0 where fit failed.
    """
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)
    x_eval = np.asarray(x_eval, dtype=float)

    deriv = np.zeros(len(x_eval))
    for i, x0 in enumerate(x_eval):
        alpha, ok = local_poly_fit(
            x_data, y_data, x0, order, h, kernel_name
        )
        if ok and len(alpha) > order:
            # alpha[order] = f^(order)(x0) for the factorial-scaled Vandermonde
            deriv[i] = alpha[order]
        # else: leave as 0.0 (safest neutral value for bias estimation)
    return deriv


# ---------------------------------------------------------------------------
# ACMSE computation
# ---------------------------------------------------------------------------


def compute_acmse(
    x_data: np.ndarray,
    y_data: np.ndarray,
    x_eval: np.ndarray,
    p: int,
    h: float,
    tau2_eval: np.ndarray,
    g_eval: np.ndarray,
    deriv_eval: np.ndarray,
    kernel_name: str = "epanechnikov",
    n: int = None,
) -> np.ndarray:
    """Compute the pointwise ACMSE for local polynomial order p and bandwidth h.

    Bias–variance decomposition::

        Odd  p: Bias^2 = (h^2 * mu2)^{p+1} * [f^{(p+1)}(k)]^2
        Even p: Bias^2 = (h^2 * mu2)^{p+2} * [f^{(p+2)}(k)]^2
        Var    = R(K) * tau^2(k) / (n * h * g(k))

    Parameters
    ----------
    x_data : np.ndarray, shape (n,)
        Training covariate values (used only for n when n is None).
    y_data : np.ndarray
        Training response values (unused directly; kept for API consistency).
    x_eval : np.ndarray, shape (m,)
        Evaluation points.
    p : int
        Local polynomial degree.
    h : float
        Bandwidth.
    tau2_eval : np.ndarray, shape (m,)
        Conditional variance estimates at x_eval.
    g_eval : np.ndarray, shape (m,)
        Design density estimates at x_eval.
    deriv_eval : np.ndarray, shape (m,)
        Estimated f^{(p+1)} (odd p) or f^{(p+2)} (even p) at x_eval.
    kernel_name : str
        Kernel name (for moment lookup).
    n : int or None
        Sample size; defaults to len(x_data).

    Returns
    -------
    np.ndarray, shape (m,)
        Pointwise ACMSE = Bias^2 + Var at each evaluation point.
    """
    if n is None:
        n = len(x_data)

    moments = kernel_moments(kernel_name)
    mu2 = moments["mu2"]
    R = moments["R"]

    # Bias exponent: p+1 for odd p, p+2 for even p
    bias_exp = (p + 1) if (p % 2 == 1) else (p + 2)

    bias_sq = (h**2 * mu2) ** bias_exp * deriv_eval**2

    g_safe = np.maximum(g_eval, 1e-10)
    var = R * tau2_eval / (n * h * g_safe)

    return bias_sq + var


def aggregate_acmse(acmse_vals: np.ndarray) -> float:
    """Aggregate pointwise ACMSE into a global criterion by summation.

    NaN values are ignored (treated as 0).

    Parameters
    ----------
    acmse_vals : np.ndarray
        Pointwise ACMSE array.

    Returns
    -------
    float
        Sum of finite ACMSE values.
    """
    return float(np.nansum(acmse_vals))


# ---------------------------------------------------------------------------
# Iterative (p, h) selection
# ---------------------------------------------------------------------------


def iterative_ph_selection(
    x_data: np.ndarray,
    y_data: np.ndarray,
    weights: np.ndarray,
    p_candidates: List[int],
    h_grid: np.ndarray,
    p0: int = 2,
    h0: float = None,
    max_iter: int = 20,
    tol: float = 1e-6,
    kernel_name: str = "epanechnikov",
    p_bar: int = 2,
    pilot_h_grid: np.ndarray = None,
    variance_model: str = "heteroscedastic",
    min_eff_n: int = 2,
) -> Tuple[int, float, dict]:
    """Iteratively select polynomial order p and bandwidth h by minimising ACMSE.

    Algorithm
    ---------
    1. Initialise (p, h) = (p0, h0 or median(h_grid)).
    2. Run a pilot LOO CV with order p_bar to choose h_bar and obtain residuals.
    3. Estimate tau^2(x) (conditional variance) via NW on squared residuals.
    4. Estimate g(x) (design density) via weighted KDE.
    5. Iterate up to max_iter times:
       a. For each p in p_candidates, compute ACMSE(p, h_cur); choose p_new.
       b. For each h in h_grid,       compute ACMSE(p_new, h);   choose h_new.
       c. Convergence: |ACMSE(p_new, h_new) - ACMSE_prev| < tol.
       d. Update (p, h).
    6. Return (p_final, h_final, info_dict).

    Parameters
    ----------
    x_data : np.ndarray, shape (n,)
        Covariate values.
    y_data : np.ndarray, shape (n,)
        Response values.
    weights : np.ndarray, shape (n,)
        Volume / importance weights for density estimation.
    p_candidates : list of int
        Candidate polynomial orders to evaluate (e.g. [1, 2, 3, 4]).
    h_grid : np.ndarray
        Candidate bandwidths.
    p0 : int
        Initial polynomial order.
    h0 : float or None
        Initial bandwidth; defaults to median of h_grid.
    max_iter : int
        Maximum number of outer iterations.
    tol : float
        Convergence tolerance on the change in total ACMSE.
    kernel_name : str
        Kernel name.
    p_bar : int
        Pilot polynomial order for variance/density estimation.
    pilot_h_grid : np.ndarray or None
        Bandwidth grid for pilot CV; defaults to h_grid.
    variance_model : str
        'heteroscedastic' (NW smoother) or any other value (homoscedastic mean).
    min_eff_n : int
        Minimum effective sample size for local polynomial fits.

    Returns
    -------
    (p_final, h_final, info_dict)
        p_final : int  – selected polynomial order
        h_final : float – selected bandwidth
        info_dict : dict with keys:
            'iterations'    : int   – number of outer iterations performed
            'converged'     : bool  – whether convergence criterion was met
            'acmse_history' : list  – total ACMSE after each iteration
            'ph_history'    : list  – (p, h) pair after each iteration
    """
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)
    weights = np.asarray(weights, dtype=float)
    n = len(x_data)

    # Default pilot h_grid
    if pilot_h_grid is None:
        pilot_h_grid = h_grid

    # Initial (p, h)
    p_cur = p0
    h_cur = float(h0) if h0 is not None else float(np.median(h_grid))

    # ------------------------------------------------------------------ #
    # Step 2: Pilot estimation → h_bar and residuals                     #
    # ------------------------------------------------------------------ #
    h_bar, residuals = pilot_estimate(
        x_data, y_data, p_bar, pilot_h_grid, kernel_name, min_eff_n
    )

    # ------------------------------------------------------------------ #
    # Step 3: Conditional variance at each training point                 #
    # ------------------------------------------------------------------ #
    if variance_model == "heteroscedastic":
        tau2 = estimate_variance_nw(
            x_data, residuals, x_data, h_bar, kernel_name
        )
    else:
        # Homoscedastic: constant variance
        tau2 = np.full(n, float(np.mean(residuals**2)))

    # ------------------------------------------------------------------ #
    # Step 4: Design density at each training point                       #
    # ------------------------------------------------------------------ #
    g = estimate_design_density(x_data, weights, x_data, h_bar, kernel_name)

    # ------------------------------------------------------------------ #
    # Helper: compute total ACMSE for given (p_val, h_val)               #
    # ------------------------------------------------------------------ #
    def _total_acmse(p_val: int, h_val: float) -> Tuple[float, np.ndarray]:
        bias_order = (p_val + 1) if (p_val % 2 == 1) else (p_val + 2)
        d = estimate_derivative(
            x_data, y_data, x_data, bias_order, h_val, kernel_name
        )
        acmse = compute_acmse(
            x_data, y_data, x_data, p_val, h_val,
            tau2, g, d, kernel_name, n
        )
        return aggregate_acmse(acmse), acmse

    # ------------------------------------------------------------------ #
    # Initial score at (p_cur, h_cur)                                     #
    # ------------------------------------------------------------------ #
    score_cur, _ = _total_acmse(p_cur, h_cur)

    acmse_history: List[float] = []
    ph_history: List[Tuple[int, float]] = []
    converged = False

    # ------------------------------------------------------------------ #
    # Step 5: Main loop                                                   #
    # ------------------------------------------------------------------ #
    for _it in range(max_iter):

        # ---- 5a: Select polynomial order --------------------------------
        best_p = p_cur
        best_p_score = np.inf  # re-evaluate all candidates fresh each iter

        for p_cand in p_candidates:
            s, _ = _total_acmse(p_cand, h_cur)
            if s < best_p_score:
                best_p_score = s
                best_p = p_cand
        p_new = best_p

        # ---- 5b: Select bandwidth ---------------------------------------
        best_h = h_cur
        best_h_score = np.inf

        for h_cand in h_grid:
            s, _ = _total_acmse(p_new, float(h_cand))
            if s < best_h_score:
                best_h_score = s
                best_h = float(h_cand)
        h_new = best_h
        score_new = best_h_score

        acmse_history.append(score_new)
        ph_history.append((p_new, h_new))

        # ---- 5c: Convergence check --------------------------------------
        if abs(score_new - score_cur) < tol:
            p_cur = p_new
            h_cur = h_new
            score_cur = score_new
            converged = True
            break

        # ---- 5d: Update -------------------------------------------------
        p_cur = p_new
        h_cur = h_new
        score_cur = score_new

    info: dict = {
        "iterations": len(acmse_history),
        "converged": converged,
        "acmse_history": acmse_history,
        "ph_history": ph_history,
    }
    return p_cur, h_cur, info
