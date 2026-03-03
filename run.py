"""
Synthetix Alpha — CLI entry point.

Usage:
    python run.py RELIANCE.NS
    python run.py TCS.NS --period 6mo
    make.bat run TICKER=INFY.NS
"""

import argparse
import os
import sys

# ── Windows UTF-8 fix ──
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv
load_dotenv()

from core.logging import get_logger
log = get_logger("synthetix.cli")


def main():
    parser = argparse.ArgumentParser(
        description="Synthetix Alpha — Multi-Agent Investment Analysis"
    )
    parser.add_argument("ticker", help="Yahoo Finance ticker (e.g. RELIANCE.NS, TCS.NS)")
    parser.add_argument("--period", default="1y", help="Data period (default: 1y)")
    parser.add_argument(
        "--no-validate", action="store_true",
        help="Skip ticker validation (faster, but no preflight check)"
    )
    args = parser.parse_args()

    from config import settings

    print("=" * 70)
    print("  \U0001f9e0  SYNTHETIX ALPHA \u2014 Multi-Agent Investment Committee")
    print("=" * 70)
    print(f"  Ticker : {args.ticker}")
    print(f"  Period : {args.period}")
    print(f"  Model  : {settings.ollama_model}")
    print("=" * 70)
    print()

    # ── Input validation ──
    ticker = args.ticker
    if not args.no_validate:
        from core.validators import validate_inputs, ValidationError
        try:
            print("  Validating ticker...")
            ticker, period = validate_inputs(args.ticker, args.period)
            print(f"  \u2713 Ticker '{ticker}' validated.\n")
        except ValidationError as exc:
            print(f"\n  \u2717 Validation failed: {exc}")
            print("  Use --no-validate to skip this check.\n")
            sys.exit(1)
    else:
        ticker = args.ticker.upper().strip()
        period = args.period

    log.info(f"CLI run started — ticker={ticker}, period={period}")

    from agents.graph import build_graph

    graph = build_graph()
    initial_state = {
        "messages": [{"role": "user", "content": f"Analyse {ticker}"}],
        "ticker": ticker,
        "stock_data": {},
        "macro_analysis": "",
        "quant_analysis": "",
        "trade_thesis": "",
        "confidence": 0.0,
    }

    print("  \u25b6 Starting agent pipeline...\n")

    result_state = {}
    for chunk in graph.stream(initial_state, stream_mode="updates"):
        for node_name, node_output in chunk.items():
            result_state.update(node_output)
            print(f"{'─' * 60}")
            print(f"  \u2705 Node: {node_name}")
            print(f"{'─' * 60}")

            if "messages" in node_output:
                for msg in node_output["messages"]:
                    content = msg.content if hasattr(msg, "content") else str(msg)
                    print(f"  \U0001f4e8 {content}")

            if node_output.get("macro_analysis"):
                print(f"\n{'─' * 40}")
                print("  \U0001f4ca MACRO ANALYSIS")
                print(f"{'─' * 40}")
                print(node_output["macro_analysis"])

            if node_output.get("quant_analysis"):
                print(f"\n{'─' * 40}")
                print("  \U0001f4c8 QUANTITATIVE ANALYSIS")
                print(f"{'─' * 40}")
                print(node_output["quant_analysis"])

            if node_output.get("trade_thesis"):
                print(f"\n{'═' * 60}")
                print("  \U0001f3af TRADE THESIS")
                print(f"{'═' * 60}")
                print(node_output["trade_thesis"])
                confidence = node_output.get("confidence", 0.0)
                bar = "\u2588" * int(confidence * 20) + "\u2591" * (20 - int(confidence * 20))
                print(f"\n  Confidence: [{bar}] {confidence:.0%}")

            print()

    # ── Save run to history ──
    try:
        from core.history import save_run
        saved_path = save_run(ticker, result_state)
        print(f"  \U0001f4be Run saved \u2192 {saved_path.name}")
    except Exception as exc:
        log.warning(f"Could not save run: {exc}")

    print("\n" + "=" * 70)
    print("  \u2705 Analysis complete.")
    print("=" * 70)
    log.info(f"CLI run complete — ticker={ticker}")


if __name__ == "__main__":
    main()
