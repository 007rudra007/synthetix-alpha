"""
Monte Carlo simulation for Value at Risk (VaR) and Expected Shortfall.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class MonteCarloResult:
    """Result container for Monte Carlo VaR simulation."""
    simulated_paths: np.ndarray       # shape: (n_paths, n_steps+1)
    var_95: float                     # 95% VaR (loss as positive number)
    var_99: float                     # 99% VaR
    expected_shortfall_95: float      # CVaR / Expected Shortfall at 95%
    expected_shortfall_99: float
    mean_final_price: float
    median_final_price: float
    n_paths: int
    n_steps: int
    horizon_days: int


def simulate_paths(
    S0: float,
    mu: float,
    sigma: float,
    horizon_days: int = 10,
    n_paths: int = 10_000,
    n_steps: int | None = None,
    seed: int | None = 42,
) -> np.ndarray:
    """
    Geometric Brownian Motion simulation.

    S_{t+1} = S_t · exp((μ - σ²/2)·Δt + σ·√Δt·Z),  Z ~ N(0,1)

    Args:
        S0: Current price.
        mu: Annualised drift (expected return).
        sigma: Annualised volatility.
        horizon_days: Simulation horizon in trading days.
        n_paths: Number of Monte Carlo paths.
        n_steps: Steps per path (defaults to horizon_days).
        seed: Random seed for reproducibility.

    Returns:
        Array of shape (n_paths, n_steps+1) with simulated price paths.
    """
    if n_steps is None:
        n_steps = horizon_days

    rng = np.random.default_rng(seed)
    dt = horizon_days / (252 * n_steps)  # fraction of trading year per step

    # Pre-compute drift and diffusion
    drift = (mu - 0.5 * sigma**2) * dt
    diffusion = sigma * np.sqrt(dt)

    # Generate random shocks
    Z = rng.standard_normal((n_paths, n_steps))

    # Log returns for each step
    log_returns = drift + diffusion * Z

    # Cumulative sum → price paths
    cum_log_returns = np.cumsum(log_returns, axis=1)
    log_S0 = np.log(S0)

    log_paths = np.zeros((n_paths, n_steps + 1))
    log_paths[:, 0] = log_S0
    log_paths[:, 1:] = log_S0 + cum_log_returns

    prices = np.exp(log_paths)
    prices[:, 0] = S0  # exact starting price (avoid float drift)
    return prices


def compute_var(
    S0: float,
    mu: float,
    sigma: float,
    horizon_days: int = 10,
    n_paths: int = 10_000,
    seed: int | None = 42,
) -> MonteCarloResult:
    """
    Run full Monte Carlo VaR analysis.

    Args:
        S0: Current price.
        mu: Annualised drift.
        sigma: Annualised volatility.
        horizon_days: VaR horizon in trading days.
        n_paths: Number of simulation paths.
        seed: Random seed.

    Returns:
        MonteCarloResult with VaR, ES, and simulated paths.
    """
    paths = simulate_paths(S0, mu, sigma, horizon_days, n_paths, seed=seed)
    final_prices = paths[:, -1]

    # P&L relative to starting price
    pnl = final_prices - S0
    losses = -pnl  # positive = loss

    # VaR: percentile of loss distribution
    var_95 = float(np.percentile(losses, 95))
    var_99 = float(np.percentile(losses, 99))

    # Expected Shortfall: mean loss beyond VaR
    es_95 = float(np.mean(losses[losses >= var_95]))
    es_99 = float(np.mean(losses[losses >= var_99]))

    return MonteCarloResult(
        simulated_paths=paths,
        var_95=var_95,
        var_99=var_99,
        expected_shortfall_95=es_95,
        expected_shortfall_99=es_99,
        mean_final_price=float(np.mean(final_prices)),
        median_final_price=float(np.median(final_prices)),
        n_paths=n_paths,
        n_steps=paths.shape[1] - 1,
        horizon_days=horizon_days,
    )
