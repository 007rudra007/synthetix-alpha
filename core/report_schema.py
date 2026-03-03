"""
Report schema for Synthetix Alpha structured output.
Defines the canonical JSON shape produced by the Consensus Agent.
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _safe_float(value, default: float = 0.0) -> float:
    """Coerce value to float, returning default on TypeError/ValueError."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value, default: int = 0) -> int:
    """Coerce value to int, returning default on TypeError/ValueError."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _analysis_id() -> str:
    return f"SYN-{str(uuid.uuid4())[:8].upper()}"


def build_report(
    ticker: str,
    model_version: str,
    executive_summary: dict,
    quant_fields: dict,
    macro_fields: dict,
    investment_pillars: dict,
    risk_matrix: dict,
) -> dict:
    """
    Assemble the canonical structured report dict.

    Args:
        ticker: e.g. "RELIANCE.NS"
        model_version: e.g. "llama3"
        executive_summary: {action, confidence_score, position_sizing, thesis_statement}
        quant_fields: {var_95_pct, var_99_pct, mc_paths, mc_horizon, garch_vol_annual}
        macro_fields: {score, outlook}
        investment_pillars: {bull_case: [...], bear_case: [...]}
        risk_matrix: {key_risks: [...], mitigation_notes: str}

    Returns:
        Fully-structured dict matching the canonical report schema.
    """
    return {
        "report_metadata": {
            "ticker": ticker,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": model_version,
            "analysis_id": _analysis_id(),
        },
        "executive_summary": {
            "action": executive_summary.get("action", "HOLD"),
            "confidence_score": round(_safe_float(executive_summary.get("confidence_score"), 0.5), 2),
            "position_sizing": executive_summary.get("position_sizing", "MODERATE"),
            "thesis_statement": executive_summary.get("thesis_statement", ""),
        },
        "quantitative_analysis": {
            "macro_sentiment": {
                "score": round(_safe_float(macro_fields.get("score"), 5.0), 1),
                "outlook": macro_fields.get("outlook", "NEUTRAL"),
            },
            "monte_carlo_simulation": {
                "paths": _safe_int(quant_fields.get("mc_paths"), 10000),
                "horizon_days": _safe_int(quant_fields.get("mc_horizon"), 10),
                "var_95_pct": round(_safe_float(quant_fields.get("var_95_pct"), 0.0), 2),
                "var_99_pct": round(_safe_float(quant_fields.get("var_99_pct"), 0.0), 2),
                "risk_probability": quant_fields.get("risk_probability", "MODERATE_PROBABILITY_LOSS"),
                "confidence_interval": 0.95,
            },
            "volatility": {
                "garch_annualised_pct": round(_safe_float(quant_fields.get("garch_vol_annual"), 0.0), 2),
                "z_score": round(_safe_float(quant_fields.get("z_score"), 0.0), 3),
            },
        },
        "investment_pillars": {
            "bull_case": investment_pillars.get("bull_case", []),
            "bear_case": investment_pillars.get("bear_case", []),
        },
        "risk_matrix": {
            "key_risks": risk_matrix.get("key_risks", []),
            "mitigation_notes": risk_matrix.get("mitigation_notes", ""),
        },
    }
