"""
Shared agent state schema for the LangGraph pipeline.
"""

from typing import Annotated, Any, TypedDict

from langgraph.graph import MessagesState


class AgentState(MessagesState):
    """
    Extended state that flows through all agents.

    Inherits `messages: list` from MessagesState.
    """
    ticker: str
    stock_data: dict                # Serialised stock data (close, returns, etc.)
    macro_analysis: str             # Output from Macro Agent
    quant_analysis: str             # Output from Quant Agent
    trade_thesis: str               # Output from Consensus Agent
    confidence: float               # Confidence score 0-1
