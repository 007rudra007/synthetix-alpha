"""
Consensus Agent — synthesises macro + quant analyses into a Trade Thesis.
Production: retries, timeout, structured logging, graceful degradation.
"""

import os
import re
import sys
import time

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
                f"[ConsensusAgent] LLM attempt {attempt}/{_MAX_RETRIES} failed: {exc}. "
                f"Retrying in {delay:.1f}s..."
            )
            time.sleep(delay)
            delay = min(delay * 2, 30)
    raise RuntimeError(
        f"LLM failed after {_MAX_RETRIES} attempts: {last_exc}"
    ) from last_exc


def consensus_agent_node(state: AgentState) -> dict:
    """
    Receives macro_analysis and quant_analysis, debates risk-reward,
    and outputs a structured Trade Thesis with a confidence score (0–1).

    Writes `trade_thesis` and `confidence` into state.
    Degrades gracefully if the LLM is unreachable.
    """
    from langchain_ollama import ChatOllama

    ticker = state.get("ticker", "Unknown")
    macro = state.get("macro_analysis", "No macro analysis available.")
    quant = state.get("quant_analysis", "No quant analysis available.")

    log.info(f"[ConsensusAgent] Starting thesis generation for {ticker}")

    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=0.4,
        timeout=_TIMEOUT,
    )

    prompt = f"""You are the Consensus Agent — the chief strategist of an investment committee.
You have received analyses from two specialist agents. Debate the risk-reward and produce
a final investment thesis.

=== MACRO AGENT ANALYSIS ===
{macro}

=== QUANTITATIVE AGENT ANALYSIS ===
{quant}

=== YOUR TASK ===
Produce a structured TRADE THESIS for {ticker} in this format:

**ACTION**: BUY / SELL / HOLD
**CONFIDENCE**: [0.00 - 1.00]
**THESIS SUMMARY**: [2-3 sentences]

**BULL CASE** (2-3 points):
- ...

**BEAR CASE** (2-3 points):
- ...

**KEY RISKS**:
- ...

**POSITION SIZING RECOMMENDATION**: Conservative / Moderate / Aggressive

**REASONING**: How you weighed macro sentiment vs quantitative risk. Reference specific numbers.

Be decisive. Pick a clear action."""

    try:
        thesis = _invoke_with_retry(llm, prompt)
        confidence = _extract_confidence(thesis)
        log.info(
            f"[ConsensusAgent] Thesis generated for {ticker} — "
            f"confidence={confidence:.2f}"
        )
    except Exception as exc:
        log.error(f"[ConsensusAgent] LLM unavailable: {exc}")
        thesis = (
            f"**ACTION**: HOLD\n"
            f"**CONFIDENCE**: 0.0\n"
            f"**THESIS SUMMARY**: Analysis could not be completed — LLM connection failed: {exc}\n\n"
            f"*Please ensure Ollama is running: `ollama serve` and the model is pulled: "
            f"`ollama pull {settings.ollama_model}`*"
        )
        confidence = 0.0

    return {
        "trade_thesis": thesis,
        "confidence": confidence,
        "messages": [
            AIMessage(
                content=(
                    f"[Consensus Agent] Trade thesis for {ticker}: "
                    f"confidence={confidence:.2f}"
                )
            )
        ],
    }


def _extract_confidence(text: str) -> float:
    """
    Extract the confidence score from the LLM response.
    Falls back to 0.5 if parsing fails.
    """
    patterns = [
        r"\*\*CONFIDENCE\*\*:\s*([\d.]+)",
        r"CONFIDENCE:\s*([\d.]+)",
        r"Confidence:\s*([\d.]+)",
        r"confidence[:\s]+([\d.]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                val = float(match.group(1))
                return float(min(max(val, 0.0), 1.0))
            except ValueError:
                continue
    log.debug("[ConsensusAgent] Could not extract confidence — defaulting to 0.5")
    return 0.5
