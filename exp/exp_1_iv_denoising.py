"""
exp_1_iv_denoising.py — Experiment 1: Automatic local-regression IV denoising.

Reproduces Stage 1 of the paper: denoise noisy cross-sectional implied-
volatility slices using local polynomial regression with ACMSE-based
bandwidth and order selection.

SVI parameters and grid settings taken from config/assumptions.yaml.
"""

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.svi_model import generate_synthetic_iv_slice
from src.smoother import smooth_iv_slice

RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

# ── SVI parameters from config/assumptions.yaml ─────────────────────────────
SVI_PARAMS = dict(a=0.030358, b=0.0503815, rho=-0.1, m=0.3, sigma_svi=0.048922)
T = 1.0
S0 = 1.0
r = 0.0
d = 0.0
NOISE_STD = 0.001
N_STRIKES = 60
K_MIN = -0.4
K_MAX = 0.4


def compute_rmse(y_hat: np.ndarray, y_true: np.ndarray) -> float:
    """RMSE over finite entries."""
    mask = np.isfinite(y_hat) & np.isfinite(y_true)
    return float(np.sqrt(np.mean((y_hat[mask] - y_true[mask]) ** 2)))


def _fill_nans(iv: np.ndarray, K_arr: np.ndarray) -> np.ndarray:
    """Linear-interpolation fill of NaN entries."""
    iv = iv.copy()
    nan = np.isnan(iv)
    if nan.any() and (~nan).sum() >= 2:
        iv[nan] = np.interp(K_arr[nan], K_arr[~nan], iv[~nan])
    return iv


def run_single_seed(seed: int, label: str) -> dict:
    """Run Experiment 1 for one random seed.

    Parameters
    ----------
    seed : int
        RNG seed passed to generate_synthetic_iv_slice.
    label : str
        Short label used for file names and console output.

    Returns
    -------
    dict
        Keys: rmse_raw, rmse_smooth, p_opt, h_opt.
    """
    # ── 1. Generate synthetic IV slice ──────────────────────────────────────
    K_grid, F, k_grid, iv_ideal, iv_noisy = generate_synthetic_iv_slice(
        S0=S0, T=T, r=r, d=d,
        n_strikes=N_STRIKES, k_min=K_MIN, k_max=K_MAX,
        noise_std=NOISE_STD, seed=seed,
        **SVI_PARAMS,
    )

    # ── 2. Apply ACMSE-selected smoother ────────────────────────────────────
    result = smooth_iv_slice(strikes=K_grid, ivs=iv_noisy)
    iv_smooth = result['iv_smooth']
    p_opt = result['p_opt']
    h_opt = result['h_opt']
    eval_K = result['eval_strikes']

    # Fill any NaN entries before computing metrics
    iv_smooth_filled = _fill_nans(iv_smooth, eval_K)

    # ── 3. Metrics ───────────────────────────────────────────────────────────
    rmse_raw = compute_rmse(iv_noisy, iv_ideal)
    rmse_smooth = compute_rmse(iv_smooth_filled, iv_ideal)

    # ── 4. Plot ──────────────────────────────────────────────────────────────
    # Convert K → log-moneyness for plotting (F=1 since r=d=0, S0=1)
    k_eval = np.log(eval_K / F)
    valid = np.isfinite(iv_smooth)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    # Left: IV curves
    ax = axes[0]
    ax.plot(k_grid, iv_ideal * 100, 'k-', lw=2, label='Ideal (SVI)')
    ax.plot(k_grid, iv_noisy * 100, 'o', color='tomato', ms=3,
            alpha=0.7, label=f'Noisy (RMSE={rmse_raw*100:.3f}%)')
    if valid.any():
        ax.plot(k_eval[valid], iv_smooth[valid] * 100, 'b-', lw=2,
                label=f'Smoothed (RMSE={rmse_smooth*100:.3f}%)')
    ax.set_xlabel('Log-moneyness k')
    ax.set_ylabel('Implied volatility (%)')
    ax.set_title(f'IV denoising — {label}')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Right: Residuals
    ax2 = axes[1]
    ax2.plot(k_grid, (iv_noisy - iv_ideal) * 1e4, 'o', color='tomato',
             ms=3, alpha=0.7, label='Noisy residuals')
    if valid.any():
        ax2.plot(k_eval[valid], (iv_smooth[valid] - iv_ideal[valid]) * 1e4,
                 'b-', lw=1.5, label='Smooth residuals')
    ax2.axhline(0, color='k', lw=0.8, ls='--')
    ax2.set_xlabel('Log-moneyness k')
    ax2.set_ylabel('IV residual (bps)')
    ax2.set_title(f'Residuals — p={p_opt}, h={h_opt:.4f}')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = RESULTS_DIR / f'exp1_{label}.png'
    fig.savefig(out_path, dpi=100, bbox_inches='tight')
    plt.close(fig)

    return {
        'rmse_raw': rmse_raw,
        'rmse_smooth': rmse_smooth,
        'p_opt': p_opt,
        'h_opt': h_opt,
    }


def run_exp1() -> dict:
    """Run Experiment 1: IV denoising for seeds 11 (main) and 10 (robustness).

    Returns
    -------
    dict
        Mapping ``{'seed_11': {...}, 'seed_10': {...}}`` with metric dicts.
    """
    print('=' * 60)
    print('Experiment 1: IV Denoising with ACMSE bandwidth selection')
    print('=' * 60)

    rows = []
    metrics = {}
    for seed in [11, 10]:
        label = f'seed{seed}'
        m = run_single_seed(seed, label)
        metrics[f'seed_{seed}'] = m
        rows.append({
            'Seed': seed,
            'RMSE raw (%)': f"{m['rmse_raw']*100:.4f}",
            'RMSE smooth (%)': f"{m['rmse_smooth']*100:.4f}",
            'Reduction (×)': f"{m['rmse_raw']/m['rmse_smooth']:.1f}×" if m['rmse_smooth'] > 0 else '—',
            'p_opt': m['p_opt'],
            'h_opt': f"{m['h_opt']:.5f}",
        })
        print(f"  Seed {seed}: RMSE(raw)={m['rmse_raw']*100:.4f}%  "
              f"RMSE(smooth)={m['rmse_smooth']*100:.4f}%  "
              f"p={m['p_opt']}  h={m['h_opt']:.5f}")

    df = pd.DataFrame(rows)
    print('\nResults table:')
    print(df.to_string(index=False))
    print(f'\nPlots saved to {RESULTS_DIR}/exp1_seed11.png and exp1_seed10.png')
    return metrics


if __name__ == '__main__':
    run_exp1()
