"""
local_poly.py – Local polynomial regression smoother.

A local polynomial of degree p is fitted at each evaluation point x0 by
weighted least squares with kernel weights:

    w_i = K((x_i - x0) / h) / h

The solution vector alpha satisfies

    alpha = argmin_a  sum_i w_i [y_i - sum_j a_j*(x_i-x0)^j/j!]^2

so that alpha[j] = f_hat^{(j)}(x0) / j!  (j-th factorial-normalised derivative).
"""

import numpy as np
from typing import Optional, Tuple

from src.kernels import kernel_weights, get_kernel


def vandermonde_local(x_data: np.ndarray, x0: float, p: int) -> np.ndarray:
    """Build the local Vandermonde matrix centred at x0 with factorial scaling.

    Column j contains (x_i - x0)^j / j! for each data point x_i.

    Parameters
    ----------
    x_data : np.ndarray, shape (n,)
        Covariate values of the data points.
    x0 : float
        Evaluation point.
    p : int
        Polynomial degree.

    Returns
    -------
    np.ndarray, shape (n, p+1)
        X[i, j] = (x_data[i] - x0)^j / j!
    """
    x_data = np.asarray(x_data, dtype=float)
    xi = x_data - x0  # centred differences (n,)
    n = len(xi)
    X = np.empty((n, p + 1), dtype=float)
    factorial = 1.0
    for j in range(p + 1):
        if j > 0:
            factorial *= j
        X[:, j] = xi**j / factorial
    return X


def local_poly_fit(
    x_data: np.ndarray,
    y_data: np.ndarray,
    x0: float,
    p: int,
    h: float,
    kernel_name: str = "epanechnikov",
    min_eff_n: int = 2,
    ridge: float = 0.0,
) -> Tuple[Optional[np.ndarray], bool]:
    """Fit a local polynomial of degree p at evaluation point x0.

    Solves the weighted least-squares system::

        alpha = (X'WX + ridge*I)^{-1} X'W y

    where X is the local Vandermonde matrix and W = diag(kernel_weights).

    Effective sample size is defined as sum(W) / max(W); if it falls below
    ``min_eff_n``, the fit is rejected.

    Parameters
    ----------
    x_data : np.ndarray, shape (n,)
        Covariate values.
    y_data : np.ndarray, shape (n,)
        Response values.
    x0 : float
        Evaluation point.
    p : int
        Polynomial degree.
    h : float
        Bandwidth.
    kernel_name : str
        Kernel name ('epanechnikov', 'quartic', 'gaussian').
    min_eff_n : int
        Minimum effective sample size for a valid fit.
    ridge : float
        Tikhonov regularisation strength (added to diagonal of X'WX).

    Returns
    -------
    (alpha, True) on success, (None, False) on failure.
    alpha : np.ndarray, shape (p+1,)
        Fitted coefficients.  Because the Vandermonde column j stores
        (x_i-x0)^j/j!, the WLS solution satisfies alpha[j] = f_hat^{(j)}(x0).
        In particular, alpha[0] = f_hat(x0) is the function estimate.
    """
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)

    w = kernel_weights(x_data, x0, h, kernel_name)  # shape (n,); equals K/h

    max_w = np.max(w)
    if max_w == 0.0:
        return None, False

    eff_n = np.sum(w) / max_w
    if eff_n < min_eff_n:
        return None, False

    X = vandermonde_local(x_data, x0, p)  # (n, p+1)
    sqrt_w = np.sqrt(w)                   # (n,)
    Xw = sqrt_w[:, np.newaxis] * X        # W^{1/2} X
    yw = sqrt_w * y_data                  # W^{1/2} y

    if ridge > 0.0:
        # Augmented system: [(W^{1/2}X); sqrt(ridge)*I] alpha = [W^{1/2}y; 0]
        p1 = p + 1
        X_aug = np.vstack([Xw, np.sqrt(ridge) * np.eye(p1)])
        y_aug = np.concatenate([yw, np.zeros(p1)])
        alpha, _, _, _ = np.linalg.lstsq(X_aug, y_aug, rcond=None)
    else:
        alpha, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)

    return alpha, True


def local_poly_predict(
    x_data: np.ndarray,
    y_data: np.ndarray,
    eval_points: np.ndarray,
    p: int,
    h: float,
    kernel_name: str = "epanechnikov",
    min_eff_n: int = 2,
) -> np.ndarray:
    """Predict fitted values at each evaluation point via local polynomial regression.

    Parameters
    ----------
    x_data : np.ndarray, shape (n,)
        Training covariate values.
    y_data : np.ndarray, shape (n,)
        Training response values.
    eval_points : np.ndarray, shape (m,)
        Points at which to predict.
    p : int
        Polynomial degree.
    h : float
        Bandwidth.
    kernel_name : str
        Kernel name.
    min_eff_n : int
        Minimum effective sample size; returns np.nan where fit fails.

    Returns
    -------
    np.ndarray, shape (m,)
        Predicted values; np.nan where local fit failed.
    """
    eval_points = np.asarray(eval_points, dtype=float)
    predictions = np.full(len(eval_points), np.nan)
    for i, x0 in enumerate(eval_points):
        alpha, ok = local_poly_fit(
            x_data, y_data, x0, p, h, kernel_name, min_eff_n
        )
        if ok:
            predictions[i] = alpha[0]
    return predictions


def hat_matrix_diagonal(
    x_data: np.ndarray,
    x0: float,
    p: int,
    h: float,
    kernel_name: str = "epanechnikov",
) -> Optional[float]:
    """Compute the diagonal element H[i,i] of the hat matrix at x0 = x_data[i].

    The hat matrix is H = X (X'WX)^{-1} X'W.  At x0 = x_data[i] the local
    Vandermonde row X[i,:] = [1, 0, ..., 0], so:

        H[i,i] = [(X'WX)^{-1}]_{00} * w_i

    where w_i = K(0) / h is the kernel weight of point i evaluated at itself.

    This value is used for the hat-matrix LOO shortcut:

        y_hat_{-i}(x_i) = (y_hat_i - H[i,i] * y_i) / (1 - H[i,i])

    Parameters
    ----------
    x_data : np.ndarray, shape (n,)
        Covariate values.
    x0 : float
        Evaluation point (should equal x_data[i] for diagonal interpretation).
    p : int
        Polynomial degree.
    h : float
        Bandwidth.
    kernel_name : str
        Kernel name.

    Returns
    -------
    float or None
        H[i,i], or None if the Gram matrix is singular.
    """
    x_data = np.asarray(x_data, dtype=float)
    w = kernel_weights(x_data, x0, h, kernel_name)  # K/h for each point

    if np.max(w) == 0.0:
        return None

    X = vandermonde_local(x_data, x0, p)  # (n, p+1)
    # Gram matrix M = X'WX
    M = X.T @ (w[:, np.newaxis] * X)  # (p+1, p+1)

    # Solve M * v = e_0  →  v[0] = [M^{-1}]_{00}
    e0 = np.zeros(p + 1)
    e0[0] = 1.0
    try:
        v = np.linalg.solve(M, e0)
    except np.linalg.LinAlgError:
        return None

    # If M is singular but linalg.solve didn't raise, check residual
    if not np.isfinite(v[0]):
        return None

    # Kernel weight at x0 itself: K(0)/h
    w_at_x0 = get_kernel(kernel_name)(np.array([0.0]))[0] / h
    return float(v[0] * w_at_x0)


def loocv_score(
    x_data: np.ndarray,
    y_data: np.ndarray,
    p: int,
    h: float,
    kernel_name: str = "epanechnikov",
    min_eff_n: int = 2,
) -> float:
    """Compute the leave-one-out cross-validation score for bandwidth h.

    Uses the hat-matrix shortcut wherever available:

        LOO residual_i = (y_i - y_hat_i) / (1 - H[i,i])

    Falls back to direct leave-one-out fitting when the hat diagonal is
    unavailable or >= 1.

    Parameters
    ----------
    x_data : np.ndarray, shape (n,)
        Covariate values.
    y_data : np.ndarray, shape (n,)
        Response values.
    p : int
        Polynomial degree.
    h : float
        Bandwidth.
    kernel_name : str
        Kernel name.
    min_eff_n : int
        Minimum effective sample size for a valid fit.

    Returns
    -------
    float
        CV(h) = mean_i [(y_i - y_hat_{-i}(x_i))^2].
        Returns np.inf if fewer than p+1 valid LOO residuals are obtained.
    """
    x_data = np.asarray(x_data, dtype=float)
    y_data = np.asarray(y_data, dtype=float)
    n = len(x_data)
    sq_errors = []

    for i in range(n):
        x0 = x_data[i]
        y0 = y_data[i]

        # Full fit at x0 (includes point i)
        alpha, ok = local_poly_fit(
            x_data, y_data, x0, p, h, kernel_name, min_eff_n
        )
        if not ok:
            continue
        y_hat_i = alpha[0]

        # Hat-matrix diagonal for efficient LOO
        h_ii = hat_matrix_diagonal(x_data, x0, p, h, kernel_name)

        if h_ii is not None and h_ii < 1.0 and np.isfinite(h_ii):
            loo_residual = (y0 - y_hat_i) / (1.0 - h_ii)
        else:
            # Direct LOO: refit without point i
            mask = np.arange(n) != i
            alpha_loo, ok_loo = local_poly_fit(
                x_data[mask], y_data[mask], x0, p, h, kernel_name, min_eff_n
            )
            if not ok_loo:
                continue
            loo_residual = y0 - alpha_loo[0]

        sq_errors.append(loo_residual**2)

    if len(sq_errors) < p + 1:
        return np.inf
    return float(np.mean(sq_errors))
