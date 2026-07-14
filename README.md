# Automatic Local Regression Denoising of Implied Volatility

Quantitative-finance Python library implementing the two-stage pipeline from the paper
*"Automatic local regression denoising of implied volatility slices with ACMSE-based
order and bandwidth selection"*.

---

## Overview

| Stage | Description |
|-------|-------------|
| **Stage 1** | Per-maturity IV denoising via local polynomial regression; polynomial order *p* and bandwidth *h* selected iteratively by minimising estimated asymptotic conditional mean squared error (ACMSE). |
| **Stage 2** | Dupire finite-difference local volatility calibration on the smoothed IV surface; compared against direct and regularised baselines. |

---

## Repository Structure

```
repo/
├── data/               # Synthetic & real data loaders (AAPL via Massive API)
├── src/                # Core library modules
│   ├── svi_model.py    # Raw SVI smile parameterisation
│   ├── black_scholes.py# BS pricing, IV inversion (vectorised)
│   ├── kernels.py      # Epanechnikov kernel and utilities
│   ├── local_poly.py   # Local polynomial regression (Eq. paper)
│   ├── acmse.py        # ACMSE estimator, pilot LOO-CV, bandwidth/order search
│   ├── smoother.py     # End-to-end IV smoother (iterative p/h selection)
│   ├── dupire.py       # FD Dupire calibration (direct, regularised, proposed)
│   ├── monte_carlo.py  # Euler MC under local vol (European & Asian)
│   └── greeks.py       # Finite-difference Delta/Gamma via spot bumping
├── exp/                # Experiment entry points
│   ├── exp_1_iv_denoising.py
│   ├── exp_2_synthetic_two_stage.py
│   ├── exp_3_greek_stability.py
│   └── exp_4_aapl_real_data.py
├── tests/              # pytest unit & integration tests (77 tests)
├── config/
│   └── assumptions.yaml   # Pre-registered implementation choices
├── results/
│   ├── RESULTS.md         # Quantitative findings
│   └── *.png / *.csv      # Plots and metric tables
└── README.md
```

---

## Experiments

| ID | Title |
|----|-------|
| `exp_1` | ACMSE IV denoising — synthetic SVI slice (seeds 11 & 10) |
| `exp_2` | Two-stage pipeline: IV smoothing → FD Dupire LV calibration |
| `exp_3` | Greek stability under sticky-strike spot sweeps (European & Asian) |
| `exp_4` | Real-data AAPL W-shaped IV surface — three-method comparison |

---

## Quick Start

```bash
# Install dependencies (all pre-installed in the provided container)
pip install numpy pandas scipy scikit-learn statsmodels matplotlib arch

# Run individual experiments
python exp/exp_1_iv_denoising.py
python exp/exp_2_synthetic_two_stage.py
python exp/exp_3_greek_stability.py
python exp/exp_4_aapl_real_data.py

# Run tests
pytest tests/ -q
```

---

## Key Results (Experiment 4 — AAPL)

| Method | Overall MARE | Avg Fail % |
|--------|-------------|-----------|
| Direct calibration | 13 – 73 % | 0 % |
| Regularised (best λ) | 17 – 48 % | 16 % |
| **Proposed (Stage 1 + Dupire)** | **0.5 – 4.7 %** | **~1.7 %** |

See `results/RESULTS.md` for full details.

---

## Configuration

All implementation assumptions are pre-registered in `config/assumptions.yaml`:

```yaml
svi:          raw-SVI formula, w(x)=a+b(ρ(x−m)+√((x−m)²+σ²))
strike_grid:  50 points (synth), 30 points (real)
noise_std:    0.001 (synth), 0.002 (real)
kernel:       Epanechnikov
candidate_p:  [1, 2, 3, 4]
pilot_p_bar:  2
variance_model: homoscedastic pseudo-Nadaraya-Watson
dupire_fd:    implicit, nonneg-clipped
mc_paths:     20000, Euler, antithetic variates
greek_bump:   0.005 × S₀
bid_ask_model: max(0.20, 0.06×C + 0.10) dollars (Exp 4)
```

---

## License

MIT
