"""
Z-score calculations for return analysis.
"""

import numpy as np
import pandas as pd


def calculate_zscore(returns: pd.Series | list | np.ndarray) -> float:
    """
    Z-score of the latest return relative to the full series.

    Z = (r_latest - μ) / σ

    Args:
        returns: Return series (any iterable of floats).

    Returns:
        Z-score of the most recent return.
    """
    arr = np.asarray(returns, dtype=float)
    if len(arr) < 2:
        return 0.0

    mu = np.mean(arr)
    sigma = np.std(arr, ddof=1)

    if sigma == 0:
        return 0.0

    return float((arr[-1] - mu) / sigma)


def rolling_zscore(returns: pd.Series | list | np.ndarray, window: int = 20) -> pd.Series:
    """
    Rolling Z-score series.

    For each point, computes z = (r_t - μ_window) / σ_window.

    Args:
        returns: Return series.
        window: Lookback window.

    Returns:
        pd.Series of rolling Z-scores.
    """
    s = pd.Series(np.asarray(returns, dtype=float))
    rolling_mean = s.rolling(window).mean()
    rolling_std = s.rolling(window).std(ddof=1)
    z = (s - rolling_mean) / rolling_std
    return z


def interpret_zscore(z: float) -> str:
    """
    Human-readable interpretation of a Z-score.
    """
    abs_z = abs(z)
    if abs_z < 1.0:
        severity = "within normal range"
    elif abs_z < 2.0:
        severity = "moderately unusual"
    elif abs_z < 3.0:
        severity = "significantly unusual"
    else:
        severity = "extremely unusual (potential outlier)"

    direction = "above" if z > 0 else "below"
    return f"Z={z:.2f}: Latest return is {direction} the mean, {severity}."
