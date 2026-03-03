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

            if node_output.get("report"):
                report = node_output["report"]
                ex = report.get("executive_summary", {})
                quant_a = report.get("quantitative_analysis", {})
                pillars = report.get("investment_pillars", {})
                risk = report.get("risk_matrix", {})
                mc = quant_a.get("monte_carlo_simulation", {})
                vol = quant_a.get("volatility", {})
                msent = quant_a.get("macro_sentiment", {})
                meta = report.get("report_metadata", {})

                action = ex.get("action", "HOLD")
                confidence = max(0.0, min(1.0, float(ex.get("confidence_score") or 0.0)))
                bar = "\u2588" * int(confidence * 20) + "\u2591" * (20 - int(confidence * 20))

                print(f"\n{'=' * 60}")
                print(f"  \U0001f3af  SYNTHETIX ALPHA REPORT")
                print(f"{'=' * 60}")
                print(f"  Analysis ID : {meta.get('analysis_id','N/A')}")
                print(f"  Ticker      : {meta.get('ticker','N/A')}")
                print(f"  Model       : {meta.get('model_version','N/A')}")
                print(f"{'=' * 60}")

                print(f"\n\U0001f4cb EXECUTIVE SUMMARY")
                print(f"  Action          : {action}")
                print(f"  Confidence      : [{bar}] {confidence:.0%}")
                print(f"  Position Sizing : {ex.get('position_sizing','N/A')}")
                print(f"  Thesis          : {ex.get('thesis_statement','')}")

                print(f"\n\U0001f4c8 QUANTITATIVE SNAPSHOT")
                print(f"  Macro Sentiment : {msent.get('outlook','N/A')} ({msent.get('score',0)}/10)")
                print(f"  GARCH Ann. Vol  : {vol.get('garch_annualised_pct',0):.2f}%")
                print(f"  95% VaR         : {mc.get('var_95_pct',0):.2f}%")
                print(f"  99% VaR         : {mc.get('var_99_pct',0):.2f}%")
                print(f"  Z-Score         : {vol.get('z_score',0):.3f}")
                print(f"  Risk Level      : {mc.get('risk_probability','N/A')}")
                print(f"  MC Paths        : {mc.get('paths',0):,} @ {mc.get('horizon_days',0)}d")

                if pillars.get("bull_case"):
                    print(f"\n\U0001f7e2 BULL CASE")
                    for b in pillars["bull_case"]:
                        print(f"  + {b.get('factor','')}: {b.get('description','')}")

                if pillars.get("bear_case"):
                    print(f"\n\U0001f534 BEAR CASE")
                    for b in pillars["bear_case"]:
                        print(f"  - {b.get('risk_type','')}: {b.get('impact','')}")

                if risk.get("key_risks"):
                    print(f"\n\u26a0 KEY RISKS")
                    for r in risk["key_risks"]:
                        print(f"  \u2022 {r}")

                print(f"\n  Mitigation: {risk.get('mitigation_notes','')}")
                print(f"{'=' * 60}")

            elif node_output.get("trade_thesis"):
                # Legacy fallback display
                thesis = node_output["trade_thesis"]
                confidence = node_output.get("confidence", 0.0)
                confidence = max(0.0, min(1.0, float(confidence if confidence is not None else 0.0)))
                bar = "\u2588" * int(confidence * 20) + "\u2591" * (20 - int(confidence * 20))
                print(f"\n{'=' * 60}")
                print("  \U0001f3af TRADE THESIS")
                print(f"{'=' * 60}")
                print(thesis)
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
