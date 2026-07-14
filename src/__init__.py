"""
src package: core implementations for IV denoising and local volatility calibration.

Modules:
    svi_model       - SVI smile generation
    black_scholes   - BS pricing, greeks, and IV inversion
    kernels         - Kernel functions for local polynomial regression
    local_poly      - Local polynomial regression smoother
    acmse           - ACMSE-based order and bandwidth selection
    smoother        - Stage 1 IV denoising pipeline
    dupire          - Finite-difference Dupire local volatility calibration
    monte_carlo     - Monte Carlo pricing under local volatility
    greeks          - Greek computation via finite differences
"""
