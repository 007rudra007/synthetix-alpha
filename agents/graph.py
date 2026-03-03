"""
LangGraph pipeline — wires up all agents into a StateGraph.
"""

import os
import sys

import numpy as np
from langchain_core.messages import HumanMessage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langgraph.graph import StateGraph, START, END

from agents.state import AgentState
from agents.macro_agent import macro_agent_node
from agents.quant_agent import quant_agent_node
from agents.consensus_agent import consensus_agent_node


def fetch_data_node(state: AgentState) -> dict:
    """
    Fetches stock data and populates state.stock_data.
    This is the first node in the graph.
    """
    from data.fetcher import fetch_stock_data

    ticker = state.get("ticker", "RELIANCE.NS")

    try:
        df = fetch_stock_data(ticker, period="1y")

        stock_data = {
            "close": df["Close"].tolist(),
            "returns": df["Returns"].tolist(),
            "log_returns": df["LogReturns"].tolist(),
            "dates": [str(d) for d in df.index.tolist()],
        }

        return {
            "stock_data": stock_data,
            "messages": [
                HumanMessage(
                    content=f"Stock data fetched for {ticker}: "
                    f"{len(df)} data points, "
                    f"latest close = ₹{df['Close'].iloc[-1]:.2f}"
                )
            ],
        }
    except Exception as e:
        return {
            "stock_data": {},
            "messages": [HumanMessage(content=f"Failed to fetch data for {ticker}: {e}")],
        }


def build_graph() -> StateGraph:
    """
    Build the Synthetix Alpha agent graph.

    Pipeline: START → fetch_data → macro → quant → consensus → END
    """
    builder = StateGraph(AgentState)

    # Add nodes
    builder.add_node("fetch_data", fetch_data_node)
    builder.add_node("macro", macro_agent_node)
    builder.add_node("quant", quant_agent_node)
    builder.add_node("consensus", consensus_agent_node)

    # Wire edges
    builder.add_edge(START, "fetch_data")
    builder.add_edge("fetch_data", "macro")
    builder.add_edge("macro", "quant")
    builder.add_edge("quant", "consensus")
    builder.add_edge("consensus", END)

    return builder.compile()


# Pre-built graph instance
app = build_graph()
