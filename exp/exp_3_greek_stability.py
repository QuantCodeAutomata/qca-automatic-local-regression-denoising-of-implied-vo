"""
exp_3_greek_stability.py — Experiment 3: Greek stability under sticky-strike
spot sweeps.

Compares Delta and Gamma as functions of spot S for three Dupire LV surfaces:
  • Ideal   – calibrated from noise-free SVI prices
  • Noisy   – calibrated from noisy prices (direct, no smoothing)
  • Proposed – calibrated after Stage-1 smoothing (two-stage method)

European call (K = 1.0, T = 1.0):
  Pricing: Monte Carlo with make_lv_interpolator (documents choice below).
  The same calibrated LV surface is held fixed as S changes (sticky strike).
  Common random numbers (seed = 42 for all calls) reduce FD noise.
  n_paths = 2000, n_steps = 52 (weekly steps) for speed.

Asian call (K = 1.0, T = 1.0, M = 12 monthly averages):
  Pricing: price_asian_call_mc, n_paths = 2000, n_steps = 120.

Greeks: central finite differences via compute_delta_gamma / sweep_greeks.
"""

import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.svi_model import generate_synthetic_iv_slice
from src.black_scholes import bs_call_price
from src.smoother import smooth_iv_slice
from src.dupire import calibrate_lv_direct
from src.monte_carlo import (
    make_lv_interpolator,
    price_european_call_mc,
    price_asian_call_mc,
)
from src.greeks import sweep_greeks

RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

SVI_PARAMS = dict(a=0.030358, b=0.0503815, rho=-0.1, m=0.3, sigma_svi=0.048922)
T = 1.0
S0 = 1.0
r = 0.0
d = 0.0
NOISE_STD = 0.001
SEED = 11
N_STRIKES = 60
K_MIN, K_MAX = -0.4, 0.4

# European call parameters
K_EUR = 1.0
S_GRID_EUR = np.linspace(0.5, 1.5, 21)   # 21-pt grid (enough for shape)
N_PATHS_EUR = 1000
N_STEPS_EUR = 26   # bi-weekly steps; CRN via fixed seed

# Asian call parameters
K_ASIAN = 1.0
M_ASIAN = 12
S_GRID_ASIAN = np.linspace(0.8, 1.2, 11)  # 11-pt grid
N_PATHS_ASIAN = 1000
N_STEPS_ASIAN = 52   # 4-5 steps per month; M=12 monitoring dates

MC_SEED = 42
BUMP_FRAC = 0.01  # 1 % relative bump (larger for MC noise tolerance)


def fill_nans(iv, K_arr):
    iv = iv.copy()
    nan = np.isnan(iv)
    if nan.any() and (~nan).sum() >= 2:
        iv[nan] = np.interp(K_arr[nan], K_arr[~nan], iv[~nan])
    return iv


def prepare_models():
    """Generate IV data and calibrate LV for ideal, noisy, and proposed models.

    Returns
    -------
    dict
        Keys: 'K_arr', 'models' (sub-dict with ideal/noisy/proposed entries).
        Each model entry: {'sigma_lv', 'lv_func', 'label', 'color', 'ls'}.
    """
    K_arr, F, k_grid, iv_ideal, iv_noisy = generate_synthetic_iv_slice(
        S0=S0, T=T, r=r, d=d,
        n_strikes=N_STRIKES, k_min=K_MIN, k_max=K_MAX,
        noise_std=NOISE_STD, seed=SEED,
        **SVI_PARAMS,
    )

    # Stage-1 smooth
    smooth_res = smooth_iv_slice(strikes=K_arr, ivs=iv_noisy)
    iv_smooth = fill_nans(smooth_res['iv_smooth'], K_arr)
    iv_smooth = np.clip(iv_smooth, 1e-4, 5.0)

    def prices_from_iv(iv):
        return np.array([bs_call_price(S0, K_arr[i], T, r, d, iv[i])
                         for i in range(len(K_arr))])

    sigma_ideal, _ = calibrate_lv_direct(
        K_arr, prices_from_iv(iv_ideal), T, S0, r, d, iv_ideal)
    sigma_noisy, _ = calibrate_lv_direct(
        K_arr, prices_from_iv(iv_noisy), T, S0, r, d, iv_noisy)
    sigma_smooth, _ = calibrate_lv_direct(
        K_arr, prices_from_iv(iv_smooth), T, S0, r, d, iv_smooth)

    def lv_func(sigma):
        return make_lv_interpolator(K_arr, sigma, T)

    models = {
        'ideal':    {'sigma_lv': sigma_ideal,  'lv_func': lv_func(sigma_ideal),
                     'label': 'Ideal',    'color': 'black',  'ls': '-'},
        'noisy':    {'sigma_lv': sigma_noisy,  'lv_func': lv_func(sigma_noisy),
                     'label': 'Noisy',    'color': 'tomato', 'ls': '--'},
        'proposed': {'sigma_lv': sigma_smooth, 'lv_func': lv_func(sigma_smooth),
                     'label': 'Proposed', 'color': 'royalblue', 'ls': '-'},
    }
    return {'K_arr': K_arr, 'models': models}


def euro_factory(lv_func, K, T, r, d):
    """Return a pricing-function factory for the European call."""
    def factory(S):
        def price_func(S_prime):
            return price_european_call_mc(
                S_prime, K, T, r, d, lv_func,
                n_paths=N_PATHS_EUR, n_steps=N_STEPS_EUR, seed=MC_SEED,
            )
        return price_func
    return factory


def asian_factory(lv_func, K, T, r, d):
    """Return a pricing-function factory for the Asian call."""
    def factory(S):
        def price_func(S_prime):
            return price_asian_call_mc(
                S_prime, K, T, r, d, lv_func,
                M=M_ASIAN, n_paths=N_PATHS_ASIAN,
                n_steps=N_STEPS_ASIAN, seed=MC_SEED,
            )
        return price_func
    return factory


def run_exp3() -> dict:
    """Run Experiment 3: Greek stability under sticky-strike spot sweeps."""
    print('=' * 60)
    print('Experiment 3: Greek stability (spot sweep)')
    print('=' * 60)

    t0 = time.time()
    data = prepare_models()
    models = data['models']

    results_eur = {}
    results_asian = {}

    # ── European call Greek sweep ─────────────────────────────────────────
    print(f'\nEuropean call (K={K_EUR}) spot sweep: {len(S_GRID_EUR)} points')
    for name, m in models.items():
        print(f'  [{name}] ...', end=' ', flush=True)
        t1 = time.time()
        greeks = sweep_greeks(
            S_grid=S_GRID_EUR,
            pricing_func_factory=euro_factory(m['lv_func'], K_EUR, T, r, d),
            bump_frac=BUMP_FRAC,
        )
        print(f'{time.time()-t1:.1f}s')
        results_eur[name] = greeks

    # ── Asian call Greek sweep ────────────────────────────────────────────
    print(f'\nAsian call (K={K_ASIAN}, M={M_ASIAN}) spot sweep: '
          f'{len(S_GRID_ASIAN)} points')
    for name, m in models.items():
        print(f'  [{name}] ...', end=' ', flush=True)
        t1 = time.time()
        greeks = sweep_greeks(
            S_grid=S_GRID_ASIAN,
            pricing_func_factory=asian_factory(m['lv_func'], K_ASIAN, T, r, d),
            bump_frac=BUMP_FRAC,
        )
        print(f'{time.time()-t1:.1f}s')
        results_asian[name] = greeks

    print(f'\nTotal elapsed: {time.time()-t0:.1f}s')

    # ── Plots: European call ──────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    ax = axes[0]
    for name, m in models.items():
        g = results_eur[name]
        ax.plot(g['S'], g['delta'], color=m['color'], ls=m['ls'],
                lw=1.8, label=m['label'])
    ax.set_xlabel('Spot S')
    ax.set_ylabel('Delta')
    ax.set_title(f'European call Delta (K={K_EUR})')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    for name, m in models.items():
        g = results_eur[name]
        ax2.plot(g['S'], g['gamma'], color=m['color'], ls=m['ls'],
                 lw=1.8, label=m['label'])
    ax2.set_xlabel('Spot S')
    ax2.set_ylabel('Gamma')
    ax2.set_title(f'European call Gamma (K={K_EUR})')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f'European call Greeks — sticky-strike LV (MC: {N_PATHS_EUR} paths, '
        f'{N_STEPS_EUR} steps)', fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'exp3_euro_greeks.png', dpi=100, bbox_inches='tight')
    plt.close(fig)

    # ── Plots: Asian call ─────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    ax = axes[0]
    for name, m in models.items():
        g = results_asian[name]
        ax.plot(g['S'], g['delta'], color=m['color'], ls=m['ls'],
                lw=1.8, label=m['label'])
    ax.set_xlabel('Spot S')
    ax.set_ylabel('Delta')
    ax.set_title(f'Asian call Delta (K={K_ASIAN}, M={M_ASIAN})')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    for name, m in models.items():
        g = results_asian[name]
        ax2.plot(g['S'], g['gamma'], color=m['color'], ls=m['ls'],
                 lw=1.8, label=m['label'])
    ax2.set_xlabel('Spot S')
    ax2.set_ylabel('Gamma')
    ax2.set_title(f'Asian call Gamma (K={K_ASIAN}, M={M_ASIAN})')
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f'Asian call Greeks — sticky-strike LV (MC: {N_PATHS_ASIAN} paths, '
        f'{N_STEPS_ASIAN} steps)', fontsize=10)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / 'exp3_asian_greeks.png', dpi=100, bbox_inches='tight')
    plt.close(fig)

    # ── Summary print ─────────────────────────────────────────────────────
    print('\nGreek range summary (European call):')
    print(f"  {'Model':<10} {'Delta min':>10} {'Delta max':>10} "
          f"{'Gamma min':>10} {'Gamma max':>10}")
    for name, m in models.items():
        g = results_eur[name]
        print(f"  {m['label']:<10} {g['delta'].min():>10.4f} "
              f"{g['delta'].max():>10.4f} {g['gamma'].min():>10.4f} "
              f"{g['gamma'].max():>10.4f}")

    print(f'\nPlots saved: exp3_euro_greeks.png, exp3_asian_greeks.png')

    return {'european': results_eur, 'asian': results_asian}


if __name__ == '__main__':
    run_exp3()
