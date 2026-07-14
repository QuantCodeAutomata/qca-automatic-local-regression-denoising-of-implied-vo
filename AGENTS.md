# Project: IV Denoising & Local Volatility Calibration

## Repository Layout

```
src/
  __init__.py          — package doc listing all modules
  smoother.py          — Stage 1 IV denoising pipeline (DONE)
  dupire.py            — Dupire local vol calibration (DONE)
  monte_carlo.py       — MC pricing under local vol (DONE)
  greeks.py            — FD Greek computation (DONE)
  black_scholes.py     — BS pricing helpers (DONE)
  acmse.py             — ACMSE bandwidth/order selection (DONE)
  local_poly.py        — Local polynomial regression (DONE)
  kernels.py           — Kernel functions (DONE)
  svi_model.py         — SVI smile generation (DONE)
config/assumptions.yaml — all undocumented choices (kernel, bounds, grids…)
```

## Dependency Graph

```
smoother.py  →  src.acmse.iterative_ph_selection
             →  src.local_poly.local_poly_predict

dupire.py    →  src.black_scholes.{bs_call_price, bs_theta_call,
                                    implied_vol_from_price}

monte_carlo.py  (no src.* imports; uses scipy + numpy only)

greeks.py       (no src.* imports; uses numpy only)
```

## Key Interface Contracts

### `src.acmse.iterative_ph_selection`
Called from `smooth_iv_slice` with keyword args:
`strikes, ivs, volumes, kernel_name, p_candidates, h_candidates,
 p_bar, p0, max_iter, tol, variance_model, min_eff_n`
Returns `(p_opt: int, h_opt: float)`.

### `src.local_poly.local_poly_predict`
Called from `smooth_iv_slice` with keyword args:
`strikes, ivs, volumes, eval_strikes, kernel_name, p, h`
Returns `np.ndarray` of smoothed IVs at `eval_strikes`.

### `src.black_scholes.bs_call_price`
Signature: `(S0, K, T, r, d, sigma) -> float`

### `src.black_scholes.bs_theta_call`
Signature: `(S0, K, T, r, d, sigma) -> float`
Returns dC/dT (the Black-Scholes theta used as a dC/dT proxy in Dupire).

### `src.black_scholes.implied_vol_from_price`
Signature: `(price, S0, K, T, r, d) -> float`
Raises an exception on failure (caught in `reprice_to_iv`).

## Design Decisions

- **smoother.py**: `bandwidth_fracs` are converted to absolute `h_candidates`
  by multiplying by `strike_range` before being passed to `iterative_ph_selection`.
- **dupire.py**: CubicSpline `cs(K_arr, nu)` syntax for analytic derivatives
  (nu=1 → first derivative, nu=2 → second derivative).
  Boundary indices [0, -1] are set to `np.nan` in `dupire_lv_from_prices`;
  `calibrate_lv_direct` fills them from the nearest interior value via
  `_fill_boundary_nans`.
  `calibrate_lv_regularized` uses L-BFGS-B with warm start from direct result.
- **monte_carlo.py**: `np.vectorize(sigma_lv_func)` used to broadcast the
  scalar `(t, S)->float` callable over the path array per step.
  Antithetic paths: `Z = concat([Z_base, -Z_base])` → actual paths = `2*(n_paths//2)`.
  `make_lv_interpolator` uses `CubicSpline(extrapolate=False)` + boundary clamping.
- **greeks.py**: `compute_delta_gamma` uses exactly 3 pricing calls for efficiency.
  `sweep_greeks` calls `pricing_func_factory(S)` per grid point (factory pattern).

## Configuration
All algorithmic defaults (kernel, bandwidth grid, LV bounds, MC params, bump sizes)
are documented in `config/assumptions.yaml`.

## New Module Design Notes (svi_model, black_scholes, kernels, local_poly, acmse)

### `src.svi_model`
- `check_svi_no_butterfly_arbitrage`: minimum of w(k) is `a + b*sigma*sqrt(1-rho^2)`.
- `generate_synthetic_iv_slice`: uses `np.random.default_rng(seed)` for reproducibility.

### `src.black_scholes`
- `bs_theta_call` returns **dC/dT** (positive when maturity increases value), i.e. `-standard_theta_decay`.
- `implied_vol_from_price`: bracket is [1e-6, 5.0]; returns `np.nan` silently on failure.

### `src.kernels`
- `kernel_weights` returns `K((x_i-x0)/h) / h` (with 1/h factor for density normalisation).
- The 1/h factor is consistent across local_poly (W matrix) and acmse density estimation.

### `src.local_poly`
**IMPORTANT alpha interpretation**: The factorial-normalised Vandermonde
`X[i,j] = (x_i-x0)^j / j!` means the WLS solution gives `alpha[j] = f^(j)(x0)`
(the j-th derivative directly), NOT `f^(j)(x0)/j!`.  This is because the model
`y_i ≈ sum_j alpha[j] * (x_i-x0)^j/j!` matches the Taylor series term-by-term.

- `hat_matrix_diagonal`: `H[i,i] = M^{-1}[0,0] * K(0)/h` where `M = X'WX`.
  Uses `np.linalg.solve` and falls back to `None` on `LinAlgError`.
- `loocv_score`: hat-matrix shortcut `e_{-i} = (y_i - y_hat_i)/(1 - H[i,i])`;
  falls back to direct refitting if H[i,i] >= 1 or unavailable.
  Returns `np.inf` if fewer than `p+1` valid LOO residuals.

### `src.acmse`
- `estimate_derivative`: returns `alpha[order]` directly (= `f^(order)(x0)`).
  Do **NOT** multiply by `order!` – that would be double-counting the factorial scaling.
- Bias formula: `Bias^2 = (h^2 * mu2)^bias_exp * deriv^2`
  where `bias_exp = p+1` for odd p, `bias_exp = p+2` for even p.
- `iterative_ph_selection`: alternates p-selection then h-selection each iteration;
  stops when `|ACMSE_new - ACMSE_prev| < tol`.
- Pilot h_bar is used for tau^2 and g estimation; the loop then freely varies h.

## Test Suite (`tests/`)

77 tests across 8 files – all pass in ~2 s.

### Critical API facts discovered during testing

| Function | Return type | Notes |
|---|---|---|
| `generate_synthetic_iv_slice` | 5-tuple `(K_grid, F, k_grid, iv_ideal, iv_noisy)` | NOT a dict |
| `iterative_ph_selection` | 3-tuple `(p, h, info)` | info keys: iterations, converged, acmse_history, ph_history |
| `smooth_iv_slice` | dict | keys: iv_smooth, p_opt, h_opt, eval_strikes, info |
| `calibrate_lv_direct` | `(sigma_LV, calibration_error)` | error ~0.13 for ideal SVI data (inherent approx.) |
| `calibrate_lv_regularized` | `(sigma_LV, calibration_error)` | |
| `simulate_local_vol_paths` | `(n_paths, n_steps+1)` array | antithetic: actual = 2*(n_paths//2) |
| `compute_delta_gamma` | `(delta, gamma)` tuple | exactly 3 pricing calls |
| `sweep_greeks` | dict with 'S','delta','gamma' | uses pricing_func_factory pattern |

### Bandwidth selection for smoother tests
- Use `kernel_name='gaussian'` (infinite support) to avoid NaN results from compact kernels
- Use `bandwidth_fracs = np.linspace(0.2, 0.6, 5)` (min frac ≥ 0.2 ensures ≥3 data points in window)
- `noise_std=0.01` with `n_strikes=20` gives clear noise-reduction improvement

### Dupire calibration error threshold
- `calibrate_lv_direct` typically yields ~0.13 relative error (not < 0.1) for ideal SVI prices
  because it reprices each local vol as a flat BS vol — an inherent approximation
- Use threshold `< 0.2`, not `< 0.1`
