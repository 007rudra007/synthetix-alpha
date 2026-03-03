"""
Quantitative Agent — GARCH volatility, Monte Carlo VaR, and Z-score.
Production: retries, timeout, structured logging, graceful degradation per model.
"""

import os
import sys
import time

import numpy as np
from langchain_core.messages import AIMessage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import settings
from core.logging import get_logger
from agents.state import AgentState

log = get_logger(__name__)

_MAX_RETRIES = settings.llm_max_retries
_TIMEOUT = settings.llm_timeout


def _invoke_with_retry(llm, prompt: str) -> str:
    """Invoke the LLM with exponential back-off retries."""
    delay = 2.0
    last_exc = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            return llm.invoke(prompt).content
        except Exception as exc:
            last_exc = exc
            log.warning(
                f"[QuantAgent] LLM attempt {attempt}/{_MAX_RETRIES} failed: {exc}. "
                f"Retrying in {delay:.1f}s..."
            )
            time.sleep(delay)
            delay = min(delay * 2, 30)
    raise RuntimeError(
        f"LLM failed after {_MAX_RETRIES} attempts: {last_exc}"
    ) from last_exc


def quant_agent_node(state: AgentState) -> dict:
    """
    Runs quantitative risk models on stock data:
    GARCH(1,1), GJR-GARCH, Monte Carlo VaR, Z-score.
    Each model degrades independently — a failed model produces an error note
    rather than crashing the entire agent.
    """
    from langchain_ollama import ChatOllama
    from models.garch import fit_garch, fit_gjr_garch
    from models.monte_carlo import compute_var
    from models.zscore import calculate_zscore, interpret_zscore

    ticker = state.get("ticker", "Unknown")
    stock_data = state.get("stock_data", {})

    log.info(f"[QuantAgent] Starting risk analysis for {ticker}")

    if not stock_data:
        log.error("[QuantAgent] No stock data in state.")
        return {
            "quant_analysis": "ERROR: No stock data available for quantitative analysis.",
            "messages": [AIMessage(content="[Quant Agent] No stock data found.")],
        }

    returns = stock_data.get("returns", [])
    close_prices = stock_data.get("close", [])
    log_returns = stock_data.get("log_returns", [])

    if len(returns) < 30:
        log.error(f"[QuantAgent] Insufficient data: {len(returns)} points.")
        return {
            "quant_analysis": f"ERROR: Only {len(returns)} data points — minimum 30 required.",
            "messages": [AIMessage(content="[Quant Agent] Insufficient data.")],
        }

    # ── 1. GARCH(1,1) ──
    garch_result = None
    try:
        garch_result = fit_garch(log_returns)
        garch_summary = (
            f"GARCH(1,1): ω={garch_result.omega:.6f}, α={garch_result.alpha:.4f}, "
            f"β={garch_result.beta:.4f}\n"
            f"Latest daily vol: {garch_result.latest_forecast * 100:.2f}%\n"
            f"Annualised vol:   {garch_result.latest_forecast * np.sqrt(252) * 100:.2f}%\n"
            f"AIC: {garch_result.aic:.2f}, BIC: {garch_result.bic:.2f}"
        )
        log.debug(f"[QuantAgent] GARCH OK — ann.vol={garch_result.latest_forecast * np.sqrt(252) * 100:.2f}%")
    except Exception as exc:
        log.warning(f"[QuantAgent] GARCH fitting failed: {exc}")
        garch_summary = f"GARCH(1,1) fitting failed: {exc}"

    # ── 2. GJR-GARCH(1,1) ──
    try:
        gjr_result = fit_gjr_garch(log_returns)
        gjr_summary = (
            f"GJR-GARCH(1,1): ω={gjr_result.omega:.6f}, α={gjr_result.alpha:.4f}, "
            f"β={gjr_result.beta:.4f}, γ={gjr_result.gamma:.4f}\n"
            f"Latest daily vol: {gjr_result.latest_forecast * 100:.2f}%\n"
            f"Annualised vol:   {gjr_result.latest_forecast * np.sqrt(252) * 100:.2f}%\n"
            f"Leverage (γ): {'Significant ⚠' if abs(gjr_result.gamma) > 0.05 else 'Negligible'}\n"
            f"AIC: {gjr_result.aic:.2f}, BIC: {gjr_result.bic:.2f}"
        )
        log.debug("[QuantAgent] GJR-GARCH OK")
    except Exception as exc:
        log.warning(f"[QuantAgent] GJR-GARCH fitting failed: {exc}")
        gjr_summary = f"GJR-GARCH(1,1) fitting failed: {exc}"

    # ── 3. Monte Carlo VaR ──
    mc_result = None
    try:
        S0 = close_prices[-1]
        mu_annual = float(np.mean(log_returns)) * 252
        sigma_annual = float(np.std(log_returns)) * np.sqrt(252)
        mc_result = compute_var(
            S0=S0,
            mu=mu_annual,
            sigma=sigma_annual,
            horizon_days=settings.mc_horizon_days,
            n_paths=settings.mc_paths,
        )
        mc_summary = (
            f"Monte Carlo VaR ({settings.mc_horizon_days}-day, {settings.mc_paths:,} paths):\n"
            f"  Current Price:           ₹{S0:.2f}\n"
            f"  95% VaR:                 ₹{mc_result.var_95:.2f} ({mc_result.var_95/S0*100:.2f}%)\n"
            f"  99% VaR:                 ₹{mc_result.var_99:.2f} ({mc_result.var_99/S0*100:.2f}%)\n"
            f"  95% Expected Shortfall:  ₹{mc_result.expected_shortfall_95:.2f}\n"
            f"  Mean final price:        ₹{mc_result.mean_final_price:.2f}\n"
            f"  Median final price:      ₹{mc_result.median_final_price:.2f}"
        )
        log.debug(f"[QuantAgent] Monte Carlo OK — 95% VaR={mc_result.var_95:.2f}")
    except Exception as exc:
        log.warning(f"[QuantAgent] Monte Carlo VaR failed: {exc}")
        mc_summary = f"Monte Carlo VaR failed: {exc}"

    # ── 4. Z-Score ──
    try:
        z = calculate_zscore(returns)
        z_interp = interpret_zscore(z)
        z_summary = f"Z-Score Analysis: {z_interp}"
        log.debug(f"[QuantAgent] Z-score={z:.3f}")
    except Exception as exc:
        log.warning(f"[QuantAgent] Z-score calculation failed: {exc}")
        z_summary = f"Z-Score calculation failed: {exc}"

    quant_report = (
        f"=== QUANTITATIVE RISK ANALYSIS: {ticker} ===\n\n"
        f"1. GARCH(1,1) Volatility Model\n{garch_summary}\n\n"
        f"2. GJR-GARCH(1,1) Asymmetric Volatility\n{gjr_summary}\n\n"
        f"3. Monte Carlo Value at Risk\n{mc_summary}\n\n"
        f"4. Return Z-Score\n{z_summary}\n\n"
        f"Data points analysed: {len(returns)}\n"
    )

    # ── 5. LLM interpretation ──
    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0.2,
        timeout=_TIMEOUT,
    )
    interp_prompt = (
        f"You are the Quantitative Risk Agent in an investment committee.\n"
        f"Given the following analysis, provide a brief (3-5 sentence) risk summary "
        f"and a risk score from 0.0 (very low risk) to 1.0 (very high risk).\n\n"
        f"{quant_report}\n\n"
        f"Format:\n- **Risk Summary**: [your summary]\n- **Risk Score**: [0.0 - 1.0]"
    )

    try:
        interpretation = _invoke_with_retry(llm, interp_prompt)
        quant_report += f"\n5. LLM Risk Interpretation\n{interpretation}"
        log.info(f"[QuantAgent] LLM interpretation complete for {ticker}")
    except Exception as exc:
        log.warning(f"[QuantAgent] LLM interpretation skipped: {exc}")

    log.info(f"[QuantAgent] Analysis complete for {ticker}")
    return {
        "quant_analysis": quant_report,
        "messages": [
            AIMessage(content=f"[Quant Agent] Completed risk analysis for {ticker}.")
        ],
    }
