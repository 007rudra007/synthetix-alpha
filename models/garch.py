"""
GARCH and GJR-GARCH volatility models.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class GARCHResult:
    """Result container for GARCH model fits."""
    model_type: str                          # "GARCH" or "GJR-GARCH"
    omega: float                             # ω — constant
    alpha: float                             # α — ARCH term
    beta: float                              # β — GARCH term
    gamma: Optional[float] = None            # γ — leverage term (GJR only)
    conditional_volatility: np.ndarray = field(default_factory=lambda: np.array([]))
    latest_forecast: float = 0.0             # σ_T (annualised %)
    aic: float = 0.0
    bic: float = 0.0


def fit_garch(returns: pd.Series | list | np.ndarray, p: int = 1, q: int = 1) -> GARCHResult:
    """
    Fit a standard GARCH(p,q) model.

    σ²_t = ω + α·ε²_{t-1} + β·σ²_{t-1}

    Args:
        returns: Log return series (decimal, not %).
        p: GARCH lag order.
        q: ARCH lag order.

    Returns:
        GARCHResult with fitted parameters and volatility series.
    """
    from arch import arch_model

    returns_array = np.asarray(returns, dtype=float) * 100  # arch expects %

    model = arch_model(returns_array, vol="Garch", p=p, q=q, mean="Constant", dist="Normal")
    result = model.fit(disp="off", show_warning=False)

    params = result.params
    cond_vol = np.asarray(result.conditional_volatility, dtype=float) / 100  # back to decimal

    return GARCHResult(
        model_type=f"GARCH({p},{q})",
        omega=float(params.get("omega", 0)),
        alpha=float(params.get("alpha[1]", 0)),
        beta=float(params.get("beta[1]", 0)),
        conditional_volatility=cond_vol,
        latest_forecast=float(cond_vol[-1]),
        aic=float(result.aic),
        bic=float(result.bic),
    )


def fit_gjr_garch(returns: pd.Series | list | np.ndarray) -> GARCHResult:
    """
    Fit a GJR-GARCH(1,1) model (asymmetric / leverage effect).

    σ²_t = ω + (α + γ·I_{t-1})·ε²_{t-1} + β·σ²_{t-1}
    where I_{t-1} = 1 if ε_{t-1} < 0 (negative return amplifies volatility).

    Returns:
        GARCHResult with gamma (leverage) parameter.
    """
    from arch import arch_model

    returns_array = np.asarray(returns, dtype=float) * 100

    model = arch_model(returns_array, vol="Garch", p=1, o=1, q=1, mean="Constant", dist="Normal")
    result = model.fit(disp="off", show_warning=False)

    params = result.params
    cond_vol = np.asarray(result.conditional_volatility, dtype=float) / 100

    return GARCHResult(
        model_type="GJR-GARCH(1,1)",
        omega=float(params.get("omega", 0)),
        alpha=float(params.get("alpha[1]", 0)),
        beta=float(params.get("beta[1]", 0)),
        gamma=float(params.get("gamma[1]", 0)),
        conditional_volatility=cond_vol,
        latest_forecast=float(cond_vol[-1]),
        aic=float(result.aic),
        bic=float(result.bic),
    )
