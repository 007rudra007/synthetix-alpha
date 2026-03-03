"""
Macro Agent — RAG-powered news/macro sentiment analysis.
Production: retries, timeout, structured logging, graceful degradation.
"""

import os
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
            response = llm.invoke(prompt)
            return response.content
        except Exception as exc:
            last_exc = exc
            log.warning(
                f"[MacroAgent] LLM attempt {attempt}/{_MAX_RETRIES} failed: {exc}. "
                f"Retrying in {delay:.1f}s..."
            )
            time.sleep(delay)
            delay = min(delay * 2, 30)

    raise RuntimeError(
        f"LLM failed after {_MAX_RETRIES} attempts: {last_exc}"
    ) from last_exc


def macro_agent_node(state: AgentState) -> dict:
    """
    Retrieves relevant news from the vector store and synthesises a macro
    sentiment report using the LLM.

    Writes `macro_analysis` into state.
    Degrades gracefully — returns a fallback message if the LLM is unreachable.
    """
    from langchain_ollama import ChatOllama
    from data.fetcher import get_vectorstore

    ticker = state.get("ticker", "Unknown")
    log.info(f"[MacroAgent] Starting analysis for {ticker}")

    llm = ChatOllama(
        model=settings.ollama_model,
        base_url=settings.ollama_base_url,
        temperature=settings.llm_temperature,
        timeout=_TIMEOUT,
    )

    # ── RAG retrieval ──
    try:
        vectorstore = get_vectorstore()
        retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
        query = (
            f"Market conditions, macro outlook, and risk factors "
            f"relevant to {ticker} India stock market"
        )
        relevant_docs = retriever.invoke(query)
        log.debug(f"[MacroAgent] Retrieved {len(relevant_docs)} docs for '{ticker}'")
    except Exception as exc:
        log.error(f"[MacroAgent] Vector store retrieval failed: {exc}")
        relevant_docs = []

    # Format context
    context_parts = []
    for i, doc in enumerate(relevant_docs, 1):
        source = doc.metadata.get("source", "Unknown")
        date = doc.metadata.get("date", "")
        category = doc.metadata.get("category", "")
        context_parts.append(
            f"[{i}] ({source}, {date}, {category})\n{doc.page_content}"
        )
    context = (
        "\n\n".join(context_parts)
        if context_parts
        else "No macro context available — analyse based on general India market knowledge."
    )

    prompt = f"""You are the Macro Analysis Agent in an investment committee.
Analyse the following news and macro data, then produce a structured macro sentiment report
for the stock: {ticker}.

=== RETRIEVED NEWS & MACRO DATA ===
{context}
===

Produce your report in the following format:
1. **Overall Sentiment**: BULLISH / BEARISH / NEUTRAL
2. **Key Macro Drivers** (3-5 bullet points)
3. **Risks & Headwinds** (2-3 bullet points)
4. **Relevance to {ticker}** (2-3 sentences)
5. **Macro Confidence Score**: 0.0 to 1.0

Be concise but rigorous. Use data and numbers from the sources."""

    # ── LLM call with retries ──
    try:
        analysis = _invoke_with_retry(llm, prompt)
        log.info(f"[MacroAgent] Analysis complete for {ticker}")
    except Exception as exc:
        log.error(f"[MacroAgent] LLM unavailable: {exc}")
        analysis = (
            f"**Overall Sentiment**: NEUTRAL\n\n"
            f"*Macro analysis unavailable — LLM connection failed: {exc}*\n\n"
            f"**Macro Confidence Score**: 0.0"
        )

    return {
        "macro_analysis": analysis,
        "messages": [
            AIMessage(content=f"[Macro Agent] Completed macro analysis for {ticker}.")
        ],
    }
