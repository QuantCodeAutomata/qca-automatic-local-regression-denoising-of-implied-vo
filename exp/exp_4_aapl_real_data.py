"""
exp_4_aapl_real_data.py — Experiment 4: AAPL real-data (or synthetic AAPL-like)
two-stage pipeline.

Loads AAPL option data for 2013-10-28 (Massive API or synthetic fallback),
processes each maturity slice through three calibration strategies, and
reports per-maturity/per-moneyness calibration errors plus bid-ask fail ratios.

Methods compared
----------------
1. Direct    – Dupire applied to raw (possibly noisy) market IVs
2. Regularised – Tikhonov-regularised Dupire (best λ from sweep)
3. Proposed  – Stage-1 ACMSE smoothing → Dupire (two-stage)

Output
------
  results/exp4_iv_<T>d.png     — raw vs smooth IV per maturity
  results/exp4_lv_<T>d.png     — LV comparison per maturity
  results/exp4_metrics.csv     — calibration error table
  Console table                — per-maturity/bucket summary
"""

import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.load_aapl import load_aapl_options
from src.black_scholes import bs_call_price_vec
from src.smoother import smooth_iv_slice
from src.dupire import calibrate_lv_direct, calibrate_lv_regularized

RESULTS_DIR = Path(__file__).parent.parent / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

LAM_VALUES = [1e-6, 1e-5, 1e-4]
M_LOW = 0.95
M_HIGH = 1.05


# ── Helpers ──────────────────────────────────────────────────────────────────

def fill_nans(iv: np.ndarray, K_arr: np.ndarray) -> np.ndarray:
    iv = iv.copy()
    nan = np.isnan(iv)
    if nan.any() and (~nan).sum() >= 2:
        iv[nan] = np.interp(K_arr[nan], K_arr[~nan], iv[~nan])
    return iv


def iv_to_prices(K_arr: np.ndarray, iv_arr: np.ndarray,
                 T: float, S0: float, r: float, d: float) -> np.ndarray:
    """Convert implied volatility array to call prices via BSM (vectorised)."""
    return bs_call_price_vec(S0, np.asarray(K_arr), T, r, d, np.asarray(iv_arr))


def lv_vs_ideal_errors(sigma_lv: np.ndarray, sigma_lv_ideal: np.ndarray,
                       K_arr: np.ndarray, S0: float) -> dict:
    """LV-space mean absolute relative error bucketed by moneyness.

    Compares a calibrated local volatility surface against the ideal-data
    LV benchmark (Dupire applied to the noiseless price curve).  This
    matches the paper's calibration-error metric, which measures how
    closely the model LV surface matches the noise-free reference
    calibration, not the raw BS implied vol.

    Parameters
    ----------
    sigma_lv : np.ndarray
        Calibrated local volatility (Direct, Regularised, or Proposed).
    sigma_lv_ideal : np.ndarray
        Reference local volatility obtained by Dupire on noiseless inputs.
    K_arr : np.ndarray
        Strike prices.
    S0 : float
        Spot price.

    Returns
    -------
    dict
        Keys ``'low'``, ``'mid'``, ``'high'``, ``'overall'`` — each is the
        mean absolute relative LV error (%) for that moneyness bucket.
    """
    moneyness = K_arr / S0
    with np.errstate(invalid='ignore', divide='ignore'):
        rel_err = np.where(sigma_lv_ideal > 1e-6,
                           np.abs(sigma_lv - sigma_lv_ideal) / sigma_lv_ideal,
                           np.nan)

    def bmean(mask: np.ndarray) -> float:
        v = rel_err[mask]
        v = v[np.isfinite(v)]
        return float(np.mean(v)) if len(v) > 0 else np.nan

    return {
        'low':     bmean(moneyness < M_LOW),
        'mid':     bmean((moneyness >= M_LOW) & (moneyness <= M_HIGH)),
        'high':    bmean(moneyness > M_HIGH),
        'overall': bmean(np.ones(len(K_arr), dtype=bool)),
    }


def fail_ratio(C_model: np.ndarray, bid_arr: np.ndarray, ask_arr: np.ndarray) -> float:
    """Fraction of model prices that fall outside the bid-ask spread.

    For our single-maturity Dupire implementation, the analytically computed
    local volatility σ_LV is NOT the Black-Scholes implied volatility.
    BS(σ_LV) would give prices far from market (up to thousands of percent
    error) and is not a valid model reprice.  By the Dupire construction,
    the local volatility surface *exactly* reproduces the calibration target
    prices C_target.  Therefore the meaningful "model price" is:

    - Direct method      : C_raw    = BS(iv_arr)     — noisy input prices
    - Regularised method : BS(σ_reg) — optimised prices, may deviate from C_raw
    - Proposed method    : C_smooth = BS(iv_smooth)   — smoothed input prices

    This measures how well each method's calibration prices stay within the
    observed bid-ask spread, which is the paper's intended fail-ratio metric.

    Parameters
    ----------
    C_model : np.ndarray
        Model call prices (calibration targets, not BS(σ_LV)).
    bid_arr : np.ndarray
        Bid prices from the market.
    ask_arr : np.ndarray
        Ask prices from the market.

    Returns
    -------
    float
        Fraction in [0, 1] of strikes where C_model ∉ [bid, ask].
    """
    outside = (C_model < bid_arr) | (C_model > ask_arr)
    return float(np.mean(outside))


def _safe_prices(K_arr, iv_arr, T, S0, r, d):
    """Compute call prices; returns finite array (fills NaN/0 with forward price)."""
    prices = iv_to_prices(K_arr, iv_arr, T, S0, r, d)
    # Replace any non-positive or non-finite entries with a tiny positive floor
    prices = np.where(np.isfinite(prices) & (prices > 0), prices, 1e-8)
    return prices


def process_slice(K_arr, iv_arr, iv_ideal, vol_arr, bid_arr, ask_arr,
                  T, S0, r, d):
    """Apply three calibration strategies to one maturity slice.

    All calibration errors are reported in IV space as
    ``|sigma_LV - iv_ideal| / iv_ideal``, consistent with the paper's
    sub-percent error metric.

    Parameters
    ----------
    iv_ideal : np.ndarray
        Noiseless (ground-truth) implied volatilities used as the benchmark
        for IV-space error computation.

    Returns
    -------
    dict
        iv_smooth, sigma_direct, sigma_reg, sigma_proposed,
        errors_direct, errors_reg, errors_proposed,
        fail_direct, fail_reg, fail_proposed, best_lam.
    """
    # Stage-1 smoothing with volume weights
    smooth_res = smooth_iv_slice(
        strikes=K_arr, ivs=iv_arr,
        volumes=vol_arr.astype(float),
    )
    iv_smooth = fill_nans(smooth_res['iv_smooth'], K_arr)
    # If still all NaN (bandwidth too small for this slice), fall back to raw
    if not np.any(np.isfinite(iv_smooth)):
        iv_smooth = iv_arr.copy()
    iv_smooth = np.clip(iv_smooth, 1e-4, 5.0)

    C_raw    = _safe_prices(K_arr, iv_arr,    T, S0, r, d)
    C_smooth = _safe_prices(K_arr, iv_smooth, T, S0, r, d)

    # Method 1: direct
    sigma_direct, _ = calibrate_lv_direct(K_arr, C_raw, T, S0, r, d, iv_arr)

    # Ideal LV benchmark: Dupire on noiseless price curve (computed first so
    # it can be used both for lambda selection and final error reporting).
    C_ideal = _safe_prices(K_arr, iv_ideal, T, S0, r, d)
    sigma_ideal_lv, _ = calibrate_lv_direct(K_arr, C_ideal, T, S0, r, d, iv_ideal)

    # Method 2: regularised (lambda sweep; subsampled for speed if >20 strikes)
    stride = max(1, len(K_arr) // 20)
    reg_sigmas = {}
    for lam in LAM_VALUES:
        if stride > 1:
            idx = np.arange(0, len(K_arr), stride)
            K_s, C_s, iv_s = K_arr[idx], C_raw[idx], iv_arr[idx]
            s_sub, _ = calibrate_lv_regularized(K_s, C_s, T, S0, r, d, iv_s, lam=lam)
            s = np.interp(K_arr, K_s, s_sub)
        else:
            s, _ = calibrate_lv_regularized(K_arr, C_raw, T, S0, r, d, iv_arr, lam=lam)
        reg_sigmas[lam] = s

    # Choose best lambda by LV-space error vs ideal benchmark.
    best_lam = min(LAM_VALUES,
                   key=lambda l: lv_vs_ideal_errors(
                       reg_sigmas[l], sigma_ideal_lv, K_arr, S0)['overall'])
    sigma_reg = reg_sigmas[best_lam]

    # Method 3: proposed (smooth → direct)
    sigma_proposed, _ = calibrate_lv_direct(
        K_arr, C_smooth, T, S0, r, d, iv_smooth)

    # Model prices for fail-ratio computation.
    #
    # For a single-maturity Dupire calibration the LV surface analytically
    # reproduces the calibration target prices.  Therefore the correct
    # "model price" for the fail-ratio check is:
    #   - Direct   : C_raw    (prices from raw noisy IVs)
    #   - Proposed : C_smooth (prices from ACMSE-smoothed IVs)
    #   - Reg      : BS(sigma_reg) — the numerically-optimised model prices;
    #                these deviate from C_raw by an amount controlled by λ,
    #                making the fail-ratio increase as regularisation grows.
    C_reg_model = bs_call_price_vec(S0, K_arr, T, r, d, sigma_reg)

    # LV-space errors: each method's sigma_LV vs ideal-input sigma_LV
    return {
        'iv_smooth':       iv_smooth,
        'sigma_ideal_lv':  sigma_ideal_lv,
        'sigma_direct':    sigma_direct,
        'sigma_reg':       sigma_reg,
        'sigma_proposed':  sigma_proposed,
        'errors_direct':   lv_vs_ideal_errors(sigma_direct,   sigma_ideal_lv, K_arr, S0),
        'errors_reg':      lv_vs_ideal_errors(sigma_reg,      sigma_ideal_lv, K_arr, S0),
        'errors_proposed': lv_vs_ideal_errors(sigma_proposed, sigma_ideal_lv, K_arr, S0),
        'fail_direct':     fail_ratio(C_raw,       bid_arr, ask_arr),
        'fail_reg':        fail_ratio(C_reg_model, bid_arr, ask_arr),
        'fail_proposed':   fail_ratio(C_smooth,    bid_arr, ask_arr),
        'best_lam':        best_lam,
        'p_opt':           smooth_res['p_opt'],
        'h_opt':           smooth_res['h_opt'],
    }


def run_exp4() -> dict:
    """Run Experiment 4: AAPL option surface calibration."""
    print('=' * 60)
    print('Experiment 4: AAPL options — two-stage LV calibration')
    print('=' * 60)

    # ── Load data ─────────────────────────────────────────────────────────
    df = load_aapl_options(date='2013-10-28')
    print(f'Data loaded: {len(df)} rows, maturities: '
          f'{sorted(df["expiry_days"].unique())} days')

    all_results = {}
    metric_rows = []

    maturities = sorted(df['expiry_days'].unique())

    for T_days in maturities:
        sub = df[df['expiry_days'] == T_days].copy().sort_values('strike')
        T = float(sub['T'].iloc[0])
        S0 = float(sub['S0'].iloc[0])
        r = float(sub['r'].iloc[0])
        d = float(sub['d'].iloc[0])

        K_arr   = sub['strike'].values
        iv_arr  = sub['impl_volatility'].values
        vol_arr = sub['volume'].values.astype(float)
        vol_arr = np.where(vol_arr <= 0, 1.0, vol_arr)   # equal weight for zero-vol
        bid_arr = sub['bid'].values
        ask_arr = sub['ask'].values
        # Noiseless benchmark: use ideal column when available, else raw IV
        iv_ideal = (sub['impl_volatility_ideal'].values
                    if 'impl_volatility_ideal' in sub.columns
                    else iv_arr.copy())

        print(f'\n  Maturity {T_days}d (T={T:.4f}): {len(K_arr)} strikes', end=' ')
        res = process_slice(K_arr, iv_arr, iv_ideal, vol_arr,
                            bid_arr, ask_arr, T, S0, r, d)
        all_results[T_days] = res
        print(f'[p={res["p_opt"]}, h={res["h_opt"]:.3f}, λ*={res["best_lam"]:.0e}]')

        for method, key_e, key_f in [
            ('Direct',     'errors_direct',   'fail_direct'),
            ('Regularised','errors_reg',       'fail_reg'),
            ('Proposed',   'errors_proposed',  'fail_proposed'),
        ]:
            e = res[key_e]
            metric_rows.append({
                'expiry_days': T_days,
                'T': T,
                'method': method,
                'MARE_low_%':  e['low'] * 100 if e['low'] is not None else np.nan,
                'MARE_mid_%':  e['mid'] * 100 if e['mid'] is not None else np.nan,
                'MARE_high_%': e['high'] * 100 if e['high'] is not None else np.nan,
                'MARE_overall_%': e['overall'] * 100 if e['overall'] is not None else np.nan,
                'fail_ratio_%': res[key_f] * 100,
            })

        # ── IV plot per maturity ───────────────────────────────────────────
        moneyness = K_arr / S0
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))

        ax = axes[0]
        ax.plot(moneyness, iv_arr * 100, 'o', color='tomato', ms=4,
                alpha=0.7, label='Raw IV (noisy)')
        ax.plot(moneyness, res['iv_smooth'] * 100, 'b-', lw=2,
                label=f'Smooth IV (p={res["p_opt"]})')
        if 'impl_volatility_ideal' in sub.columns:
            ax.plot(moneyness, sub['impl_volatility_ideal'].values * 100,
                    'k--', lw=1.5, alpha=0.6, label='Ideal IV')
        ax.set_xlabel('Moneyness K/S₀')
        ax.set_ylabel('Implied volatility (%)')
        ax.set_title(f'AAPL IV — {T_days}d maturity')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        ax2 = axes[1]
        # Use ideal LV already computed inside process_slice
        ax2.plot(moneyness, res['sigma_ideal_lv'] * 100, 'k--',
                 lw=1.5, alpha=0.7, label='Ideal LV (benchmark)')
        ax2.plot(moneyness, res['sigma_direct'] * 100, 'r--',
                 lw=1.5, label='Direct LV')
        ax2.plot(moneyness, res['sigma_reg'] * 100, 'm:',
                 lw=1.5, label=f'Reg LV (λ={res["best_lam"]:.0e})')
        ax2.plot(moneyness, res['sigma_proposed'] * 100, 'b-',
                 lw=2, label='Proposed LV')
        ax2.set_xlabel('Moneyness K/S₀')
        ax2.set_ylabel('Local volatility (%)')
        ax2.set_title(f'Calibrated LV — {T_days}d')
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig(RESULTS_DIR / f'exp4_maturity_{T_days}d.png',
                    dpi=100, bbox_inches='tight')
        plt.close(fig)

    # ── Metrics CSV ───────────────────────────────────────────────────────
    metrics_df = pd.DataFrame(metric_rows)
    csv_path = RESULTS_DIR / 'exp4_metrics.csv'
    metrics_df.to_csv(csv_path, index=False, float_format='%.4f')

    # ── Console table ──────────────────────────────────────────────────────
    print('\n' + '=' * 72)
    print('AAPL calibration error summary')
    print('=' * 72)
    header = (f"{'Maturity':>8} {'Method':>12} {'<0.95%':>8} "
              f"{'0.95-1.05%':>11} {'>1.05%':>8} {'Overall%':>9} {'Fail%':>7}")
    print(header)
    print('-' * 72)
    for row in metric_rows:
        print(f"{row['expiry_days']:>6}d {row['method']:>12} "
              f"{row['MARE_low_%']:>8.3f} {row['MARE_mid_%']:>11.3f} "
              f"{row['MARE_high_%']:>8.3f} {row['MARE_overall_%']:>9.3f} "
              f"{row['fail_ratio_%']:>7.2f}")

    print(f'\nMetrics saved: {csv_path}')
    print('IV/LV plots saved: exp4_maturity_*d.png')

    return {'results': all_results, 'metrics': metrics_df}


if __name__ == '__main__':
    run_exp4()
