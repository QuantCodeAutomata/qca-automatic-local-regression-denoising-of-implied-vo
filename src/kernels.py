"""
kernels.py – Kernel functions for local polynomial regression.

Each kernel K satisfies int K(u) du = 1.  The local polynomial weight at
data point x_i for bandwidth h and evaluation point x0 is:

    w_i = K((x_i - x0) / h) / h

Kernel constants (used in asymptotic bias/variance formulae)
------------------------------------------------------------
Epanechnikov:  mu2 = 1/5,   R = 3/5,   mu4 = 1/7
Quartic:       mu2 = 1/7,   R = 5/7,   mu4 = 1/21
Gaussian:      mu2 = 1,     R = 1/(2*sqrt(pi)), mu4 = 3
"""

import numpy as np


def epanechnikov_kernel(u: np.ndarray) -> np.ndarray:
    """Epanechnikov kernel: K(u) = 0.75*(1-u^2) for |u| <= 1, else 0.

    Parameters
    ----------
    u : np.ndarray
        Standardised distance (x_i - x0) / h.

    Returns
    -------
    np.ndarray
        Kernel weights K(u).
    """
    u = np.asarray(u, dtype=float)
    return np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u**2), 0.0)


def quartic_kernel(u: np.ndarray) -> np.ndarray:
    """Quartic (biweight) kernel: K(u) = (15/16)*(1-u^2)^2 for |u| <= 1, else 0.

    Parameters
    ----------
    u : np.ndarray
        Standardised distance (x_i - x0) / h.

    Returns
    -------
    np.ndarray
        Kernel weights K(u).
    """
    u = np.asarray(u, dtype=float)
    return np.where(np.abs(u) <= 1.0, (15.0 / 16.0) * (1.0 - u**2) ** 2, 0.0)


def gaussian_kernel(u: np.ndarray) -> np.ndarray:
    """Gaussian kernel: K(u) = (1/sqrt(2*pi)) * exp(-u^2/2).

    Parameters
    ----------
    u : np.ndarray
        Standardised distance (x_i - x0) / h.

    Returns
    -------
    np.ndarray
        Kernel weights K(u).
    """
    u = np.asarray(u, dtype=float)
    return np.exp(-0.5 * u**2) / np.sqrt(2.0 * np.pi)


_KERNEL_REGISTRY: dict = {
    "epanechnikov": epanechnikov_kernel,
    "quartic": quartic_kernel,
    "gaussian": gaussian_kernel,
}


def get_kernel(name: str):
    """Return the kernel function corresponding to the given name.

    Parameters
    ----------
    name : str
        One of 'epanechnikov', 'quartic', 'gaussian'.

    Returns
    -------
    callable
        The kernel function K(u).

    Raises
    ------
    KeyError
        If the name is not recognised.
    """
    if name not in _KERNEL_REGISTRY:
        raise KeyError(
            f"Unknown kernel '{name}'. Available: {list(_KERNEL_REGISTRY.keys())}"
        )
    return _KERNEL_REGISTRY[name]


def kernel_weights(
    x_i: np.ndarray,
    x0: float,
    h: float,
    kernel_name: str = "epanechnikov",
) -> np.ndarray:
    """Compute kernel weights for local polynomial regression.

    Returns K((x_i - x0) / h) / h for each data point, which equals the
    unnormalised weight K((x_i - x0) / h) scaled by 1/h for density
    normalisation.

    Parameters
    ----------
    x_i : np.ndarray
        Covariate values of the data points.
    x0 : float
        Evaluation point.
    h : float
        Bandwidth (> 0).
    kernel_name : str
        Name of the kernel ('epanechnikov', 'quartic', 'gaussian').

    Returns
    -------
    np.ndarray
        Weight w_i = K((x_i - x0) / h) / h for each data point.
    """
    x_i = np.asarray(x_i, dtype=float)
    u = (x_i - x0) / h
    return get_kernel(kernel_name)(u) / h
