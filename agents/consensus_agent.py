"""
Consensus Agent — synthesises macro + quant analyses into a structured Trade Thesis.
Production: retries, timeout, structured logging, graceful degradation.
Output: canonical JSON report matching the Synthetix Alpha report schema.
"""

import json
import os
import re
import sys
import time

import numpy as np
from langchain_core.messages import AIMessage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import settings
from core.logging import get_logger
from core.report_schema import build_report
from agents.state import AgentState

log = get_logger(__name__)

_MAX_RETRIES = settings.llm_max_retries
_TIMEOUT = settings.llm_timeout


def _invoke_with_retry(llm, prompt: str) -> str:
    delay = 2.0
    last_exc = None
    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            return llm.invoke(prompt).content
        except Exception as exc:
            last_exc = exc
            log.warning(f"[ConsensusAgent] Attempt {attempt}/{_MAX_RETRIES} failed: {exc}. Retrying in {delay:.1f}s...")
            time.sleep(delay)
            delay = min(delay * 2, 30)
    raise RuntimeError(f"LLM failed after {_MAX_RETRIES} attempts: {last_exc}") from last_exc


def _extract_json_block(text: str) -> dict | None:
    """Extract the first JSON object found in the LLM response."""
    # Try fenced code block first (greedy so nested braces are kept)
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        raw = fenced.group(1)
        # Normalise: find outermost { … } to strip any surrounding whitespace noise
        start = raw.find("{")
        end = raw.rfind("}") + 1
        raw = raw[start:end] if start != -1 and end > start else raw
    else:
        # Find first { … } span in bare response
        start = text.find("{")
        end = text.rfind("}") + 1
        raw = text[start:end] if start != -1 and end > start else ""

    if not raw:
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


def _extract_quant_fields(state: AgentState) -> dict:
    """Pull numerical fields directly from quant_analysis text and stock_data."""
    sd = state.get("stock_data", {})
    lr = sd.get("log_returns", [])
    cp = sd.get("close", [])

    fields = {
        "mc_paths": settings.mc_paths,
        "mc_horizon": settings.mc_horizon_days,
        "garch_vol_annual": 0.0,
        "var_95_pct": 0.0,
        "var_99_pct": 0.0,
        "risk_probability": "MODERATE_PROBABILITY_LOSS",
        "z_score": 0.0,
    }

    if lr and len(lr) > 30 and cp:
        try:
            from models.garch import fit_garch
            from models.monte_carlo import compute_var
            from models.zscore import calculate_zscore

            gr = fit_garch(lr)
            fields["garch_vol_annual"] = round(gr.latest_forecast * np.sqrt(252) * 100, 2)

            S0 = cp[-1]
            mu_a = float(np.mean(lr)) * 252
            sig_a = float(np.std(lr)) * np.sqrt(252)
            mc = compute_var(S0, mu_a, sig_a, settings.mc_horizon_days, settings.mc_paths, seed=settings.mc_seed)
            fields["var_95_pct"] = round(mc.var_95 / S0 * 100, 2)
            fields["var_99_pct"] = round(mc.var_99 / S0 * 100, 2)

            # Classify risk level
            if fields["var_95_pct"] > 8:
                fields["risk_probability"] = "HIGH_PROBABILITY_LOSS"
            elif fields["var_95_pct"] > 4:
                fields["risk_probability"] = "MODERATE_PROBABILITY_LOSS"
            else:
                fields["risk_probability"] = "LOW_PROBABILITY_LOSS"

            from data.fetcher import fetch_stock_data  # z-score on returns
            returns = sd.get("returns", [])
            if returns:
                fields["z_score"] = round(float(calculate_zscore(returns)), 3)
        except Exception as exc:
            log.warning(f"[ConsensusAgent] Quant field extraction failed: {exc}")

    return fields


def consensus_agent_node(state: AgentState) -> dict:
    """
    Receives macro_analysis and quant_analysis, deliberates, and produces:
    - trade_thesis: raw deliberation text (kept for display)
    - report: canonical structured JSON matching the Synthetix Alpha report schema
    - confidence: float 0–1 extracted from the report
    """
    from langchain_ollama import ChatOllama

    ticker = state.get("ticker", "Unknown")
    macro = state.get("macro_analysis", "No macro analysis available.")
    quant = state.get("quant_analysis", "No quant analysis available.")

    log.info(f"[ConsensusAgent] Starting structured thesis for {ticker}")

    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0.3,
        timeout=_TIMEOUT,
    )

    # ── Ask LLM for structured deliberation ──────────────────────
    prompt = f"""You are the Consensus Agent — chief strategist of an investment committee.
Debate the following analyses and produce a structured investment thesis.

=== MACRO AGENT ANALYSIS ===
{macro}

=== QUANTITATIVE AGENT ANALYSIS ===
{quant}

=== OUTPUT FORMAT (respond with ONLY valid JSON, no extra text) ===
{{
  "action": "BUY" | "SELL" | "HOLD",
  "confidence_score": <float 0.0-1.0>,
  "position_sizing": "CONSERVATIVE" | "MODERATE" | "AGGRESSIVE",
  "thesis_statement": "<2-3 sentence summary>",
  "macro_score": <float 1.0-10.0, where 10=extremely bullish>,
  "macro_outlook": "BULLISH" | "BEARISH" | "NEUTRAL",
  "bull_case": [
    {{"factor": "<name>", "description": "<detail>"}},
    {{"factor": "<name>", "description": "<detail>"}},
    {{"factor": "<name>", "description": "<detail>"}}
  ],
  "bear_case": [
    {{"risk_type": "<name>", "impact": "<detail>"}},
    {{"risk_type": "<name>", "impact": "<detail>"}}
  ],
  "key_risks": ["<risk1>", "<risk2>", "<risk3>"],
  "mitigation_notes": "<1-2 sentences>"
}}

Be decisive. Use specific numbers from the analyses. Output ONLY the JSON object."""

    raw_text = ""
    llm_json = None

    try:
        raw_text = _invoke_with_retry(llm, prompt)
        llm_json = _extract_json_block(raw_text)
        if llm_json is None:
            raise ValueError("No valid JSON found in LLM response.")
        log.info(f"[ConsensusAgent] Structured JSON extracted for {ticker}")
    except Exception as exc:
        log.error(f"[ConsensusAgent] LLM/JSON failed: {exc}. Using fallback.")
        llm_json = {
            "action": "HOLD",
            "confidence_score": 0.0,
            "position_sizing": "CONSERVATIVE",
            "thesis_statement": "Analysis currently unavailable. Please retry once the LLM service is reachable.",
            "macro_score": 5.0,
            "macro_outlook": "NEUTRAL",
            "bull_case": [],
            "bear_case": [],
            "key_risks": ["LLM unavailable"],
            "mitigation_notes": f"Ensure Ollama is running: `ollama serve && ollama pull {settings.ollama_model}`",
        }

    # ── Extract quant fields from models directly ─────────────────
    quant_fields = _extract_quant_fields(state)

    # ── Build canonical report ────────────────────────────────────
    report = build_report(
        ticker=ticker,
        model_version=settings.ollama_model,
        executive_summary={
            "action": llm_json.get("action", "HOLD"),
            "confidence_score": llm_json.get("confidence_score", 0.0),
            "position_sizing": llm_json.get("position_sizing", "MODERATE"),
            "thesis_statement": llm_json.get("thesis_statement", ""),
        },
        quant_fields=quant_fields,
        macro_fields={
            "score": llm_json.get("macro_score", 5.0),
            "outlook": llm_json.get("macro_outlook", "NEUTRAL"),
        },
        investment_pillars={
            "bull_case": llm_json.get("bull_case", []),
            "bear_case": llm_json.get("bear_case", []),
        },
        risk_matrix={
            "key_risks": llm_json.get("key_risks", []),
            "mitigation_notes": llm_json.get("mitigation_notes", ""),
        },
    )

    confidence = report["executive_summary"]["confidence_score"]
    action = report["executive_summary"]["action"]

    log.info(f"[ConsensusAgent] Report built — action={action}, confidence={confidence:.2f}")

    # Keep raw deliberation text for display/debugging
    trade_thesis = (
        f"**ACTION**: {action}\n"
        f"**CONFIDENCE**: {confidence}\n"
        f"**THESIS SUMMARY**: {report['executive_summary']['thesis_statement']}\n\n"
        f"**BULL CASE**:\n"
        + "\n".join(f"- **{b.get('factor','')}**: {b.get('description','')}" for b in llm_json.get("bull_case", []))
        + "\n\n**BEAR CASE**:\n"
        + "\n".join(f"- **{b.get('risk_type','')}**: {b.get('impact','')}" for b in llm_json.get("bear_case", []))
        + f"\n\n**KEY RISKS**:\n"
        + "\n".join(f"- {r}" for r in llm_json.get("key_risks", []))
        + f"\n\n**POSITION SIZING**: {report['executive_summary']['position_sizing']}"
        + f"\n\n**MITIGATION**: {llm_json.get('mitigation_notes', '')}"
    )

    return {
        "trade_thesis": trade_thesis,
        "confidence": confidence,
        "report": report,
        "messages": [
            AIMessage(content=f"[Consensus Agent] {action} @ {confidence:.0%} confidence for {ticker}")
        ],
    }
