"""
Synthetix Alpha — Production Streamlit Dashboard
Premium dark-theme multi-agent investment committee interface.

Run:  streamlit run dashboard/app.py
      make.bat dashboard
"""

import json
import os
import re
import sys

import numpy as np
import streamlit as st

# ── Path & Config ──────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT_DIR, ".env"))

from config import settings
from core.logging import get_logger
from core.history import load_recent_runs, run_to_markdown, save_run
from dashboard.components import (
    COLORS,
    inject_custom_css,
    render_header,
    render_agent_trace,
    render_confidence_gauge,
    render_price_chart,
    render_volatility_chart,
    render_monte_carlo_chart,
    render_thesis_card,
)

log = get_logger("synthetix.dashboard")

# ═══════════════════════════════════════════════════════════════
# Page Config
# ═══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Synthetix Alpha",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()


# ═══════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    st.markdown("---")

    ticker_input = st.text_input(
        "📈 Ticker Symbol",
        value="RELIANCE.NS",
        help="Yahoo Finance ticker — e.g. RELIANCE.NS, TCS.NS, INFY.NS",
        key="ticker_input",
    )

    period = st.selectbox(
        "📅 Data Period",
        options=["1mo", "3mo", "6mo", "1y", "2y"],
        index=3,
        key="period_select",
    )

    st.markdown("---")
    st.markdown("### 🤖 Model")
    model_name = st.text_input(
        "Ollama Model",
        value=settings.ollama_model,
        key="model_input",
    )

    st.markdown("---")
    st.markdown("### 📊 Monte Carlo")
    mc_paths = st.slider("Simulation Paths", 1_000, 50_000, settings.mc_paths, step=1_000)
    mc_horizon = st.slider("Horizon (days)", 5, 30, settings.mc_horizon_days)

    st.markdown("---")
    run_btn = st.button("🚀 Run Analysis", use_container_width=True, key="run_btn")

    st.markdown("---")
    st.markdown(
        f"""<div style="text-align:center;color:{COLORS['text_muted']};font-size:0.8em;">
        Synthetix Alpha v1.0<br>LangGraph + Ollama ({model_name})
        </div>""",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════
# Tab layout
# ═══════════════════════════════════════════════════════════════
render_header()
tab_analysis, tab_history = st.tabs(["🔬 Analysis", "📜 History"])


# ─── Helper: render error card ──────────────────────────────────
def _error_card(title: str, detail: str):
    st.markdown(
        f"""<div class="glass-card" style="border-left:4px solid {COLORS['red']};">
        <h3 style="color:{COLORS['red']}!important;">❌ {title}</h3>
        <p style="color:{COLORS['text_secondary']};font-family:'JetBrains Mono',monospace;
                  font-size:0.85em;line-height:1.6;">{detail}</p>
        </div>""",
        unsafe_allow_html=True,
    )


# ─── Helper: download buttons ───────────────────────────────────
def _download_buttons(result_state: dict, ticker: str):
    col_json, col_md = st.columns(2)
    payload = {
        "ticker": ticker,
        "confidence": result_state.get("confidence", 0),
        "trade_thesis": result_state.get("trade_thesis", ""),
        "macro_analysis": result_state.get("macro_analysis", ""),
        "quant_analysis": result_state.get("quant_analysis", ""),
    }
    with col_json:
        st.download_button(
            "⬇️ Download JSON",
            data=json.dumps(payload, indent=2, ensure_ascii=False),
            file_name=f"synthetix_{ticker.replace('.','_')}.json",
            mime="application/json",
            use_container_width=True,
        )
    with col_md:
        from core.history import run_to_markdown
        md = run_to_markdown(payload)
        st.download_button(
            "⬇️ Download Report (MD)",
            data=md,
            file_name=f"synthetix_{ticker.replace('.','_')}.md",
            mime="text/markdown",
            use_container_width=True,
        )


# ═══════════════════════════════════════════════════════════════
# Tab 1 — Analysis
# ═══════════════════════════════════════════════════════════════
with tab_analysis:

    # Show last result without re-running
    if not run_btn and "result_state" in st.session_state:
        prev = st.session_state["result_state"]
        prev_ticker = st.session_state.get("result_ticker", "")
        st.info(
            f"Showing last analysis for **{prev_ticker}**. "
            "Click **Run Analysis** to refresh.",
            icon="ℹ️",
        )
        thesis_text = prev.get("trade_thesis", "")
        action_match = re.search(r"\*\*ACTION\*\*:\s*(BUY|SELL|HOLD)", thesis_text, re.IGNORECASE)
        action = action_match.group(1).upper() if action_match else "HOLD"
        col_t, col_g = st.columns([2, 1])
        with col_t:
            render_thesis_card(thesis_text, action)
        with col_g:
            st.plotly_chart(
                render_confidence_gauge(prev.get("confidence", 0)),
                use_container_width=True,
            )
        _download_buttons(prev, prev_ticker)
        st.stop()

    if not run_btn:
        # Landing state
        st.markdown(
            f"""<div style="text-align:center;padding:60px 20px;">
            <div style="font-size:4em;margin-bottom:20px;">🧠</div>
            <h2 style="color:{COLORS['text_secondary']};font-weight:300;">
                Configure a ticker in the sidebar and click
                <span style="color:{COLORS['teal_light']};font-weight:600;">Run Analysis</span>
            </h2>
            <p style="color:{COLORS['text_muted']};max-width:600px;margin:20px auto;line-height:1.8;">
                Three AI agents — Macro, Quantitative, and Consensus — collaborate to produce
                a comprehensive investment thesis with confidence scoring.
            </p></div>""",
            unsafe_allow_html=True,
        )
        st.stop()

    # ── Validation ───────────────────────────────────────────────
    os.environ["OLLAMA_MODEL"] = model_name

    from core.validators import validate_inputs, ValidationError

    with st.spinner("Validating ticker..."):
        try:
            ticker, validated_period = validate_inputs(ticker_input, period)
        except ValidationError as exc:
            _error_card("Validation Error", str(exc))
            st.stop()

    # ── Pipeline ─────────────────────────────────────────────────
    progress_bar = st.progress(0, text="Initialising agents...")
    col_trace, col_charts = st.columns([1, 1.5], gap="large")

    with col_trace:
        st.markdown(
            f"### <span style='color:{COLORS['teal_light']}'>🔄 Agent Traces</span>",
            unsafe_allow_html=True,
        )
        trace_box = st.container()

    with col_charts:
        st.markdown(
            f"### <span style='color:{COLORS['amber']}'>📊 Analytics</span>",
            unsafe_allow_html=True,
        )
        chart_box = st.container()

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

    result_state: dict = {}
    step = 0
    total = 4

    try:
        for chunk in graph.stream(initial_state, stream_mode="updates"):
            for node_name, node_output in chunk.items():
                step += 1
                progress_bar.progress(
                    min(step / total, 1.0),
                    text=f"Running: {node_name}...",
                )
                result_state.update(node_output)

                # ── fetch_data ──
                if node_name == "fetch_data":
                    sd = node_output.get("stock_data", {})
                    n = len(sd.get("close", []))
                    price = sd["close"][-1] if sd.get("close") else 0
                    with trace_box:
                        render_agent_trace(
                            "Data Fetcher",
                            f"Fetched <b>{n}</b> data points for {ticker}<br>"
                            f"Latest close: <b>₹{price:.2f}</b>",
                            icon="📥",
                        )
                    if sd.get("close") and sd.get("dates"):
                        with chart_box:
                            st.plotly_chart(
                                render_price_chart(sd["dates"], sd["close"], ticker),
                                use_container_width=True,
                            )

                # ── macro ──
                elif node_name == "macro":
                    text = node_output.get("macro_analysis", "")
                    with trace_box:
                        render_agent_trace(
                            "Macro Agent",
                            (text[:400] + "…" if len(text) > 400 else text).replace("\n", "<br>"),
                            icon="🌍",
                        )

                # ── quant ──
                elif node_name == "quant":
                    text = node_output.get("quant_analysis", "")
                    with trace_box:
                        render_agent_trace(
                            "Quant Agent",
                            (text[:400] + "…" if len(text) > 400 else text).replace("\n", "<br>"),
                            icon="📐",
                        )
                    # charts
                    try:
                        from models.garch import fit_garch
                        from models.monte_carlo import compute_var

                        sd = result_state.get("stock_data", {})
                        lr = sd.get("log_returns", [])
                        cp = sd.get("close", [])
                        dates = sd.get("dates", [])

                        if lr and len(lr) > 30:
                            gr = fit_garch(lr)
                            with chart_box:
                                st.plotly_chart(
                                    render_volatility_chart(
                                        dates, gr.conditional_volatility.tolist(), ticker
                                    ),
                                    use_container_width=True,
                                )
                                S0 = cp[-1]
                                mu_a = float(np.mean(lr)) * 252
                                sig_a = float(np.std(lr)) * np.sqrt(252)
                                mc = compute_var(S0, mu_a, sig_a, mc_horizon, mc_paths)
                                st.plotly_chart(
                                    render_monte_carlo_chart(
                                        mc.simulated_paths, S0, mc.var_95, ticker
                                    ),
                                    use_container_width=True,
                                )
                    except Exception as chart_exc:
                        log.warning(f"Chart error: {chart_exc}")
                        with chart_box:
                            st.warning(f"Chart rendering error: {chart_exc}")

                # ── consensus ──
                elif node_name == "consensus":
                    with trace_box:
                        render_agent_trace(
                            "Consensus Agent", "Trade thesis generated ✅", icon="🎯"
                        )

    except Exception as exc:
        log.error(f"Pipeline error: {exc}", exc_info=True)
        progress_bar.empty()
        _error_card(
            "Pipeline Error",
            f"{exc}<br><br>"
            f"Check that Ollama is running: <code>ollama serve</code><br>"
            f"And the model is available: <code>ollama pull {model_name}</code>",
        )
        st.stop()

    progress_bar.progress(1.0, text="✅ Analysis complete!")

    # ── Save run ──
    try:
        save_run(ticker, result_state)
        log.info(f"Run saved for {ticker}")
    except Exception as exc:
        log.warning(f"Could not save run: {exc}")

    # ── Store in session state ──
    st.session_state["result_state"] = result_state
    st.session_state["result_ticker"] = ticker

    # ── Trade Thesis ─────────────────────────────────────────────
    st.markdown("---")
    st.markdown(
        f"### <span style='color:{COLORS['teal_light']}'>🎯 Trade Thesis</span>",
        unsafe_allow_html=True,
    )

    thesis_text = result_state.get("trade_thesis", "No thesis generated.")
    confidence = result_state.get("confidence", 0.0)
    action_match = re.search(r"\*\*ACTION\*\*:\s*(BUY|SELL|HOLD)", thesis_text, re.IGNORECASE)
    action = action_match.group(1).upper() if action_match else "HOLD"

    col_t, col_g = st.columns([2, 1])
    with col_t:
        render_thesis_card(thesis_text, action)
    with col_g:
        st.plotly_chart(render_confidence_gauge(confidence), use_container_width=True)
        sd = result_state.get("stock_data", {})
        if sd.get("close"):
            st.metric("Latest Close", f"₹{sd['close'][-1]:.2f}")
        st.metric("Confidence", f"{confidence:.0%}")
        st.metric("Action", action)

    # ── Download ─────────────────────────────────────────────────
    st.markdown("---")
    _download_buttons(result_state, ticker)

    # ── Full reports ─────────────────────────────────────────────
    st.markdown("---")
    with st.expander("📊 Full Macro Analysis"):
        st.markdown(result_state.get("macro_analysis", "N/A"))
    with st.expander("📐 Full Quantitative Analysis"):
        st.code(result_state.get("quant_analysis", "N/A"), language=None)


# ═══════════════════════════════════════════════════════════════
# Tab 2 — History
# ═══════════════════════════════════════════════════════════════
with tab_history:
    st.markdown(
        f"### <span style='color:{COLORS['amber']}'>📜 Analysis History</span>",
        unsafe_allow_html=True,
    )

    runs = load_recent_runs(n=20)

    if not runs:
        st.markdown(
            f"""<div style="text-align:center;padding:40px;color:{COLORS['text_muted']};">
            No past runs yet. Run an analysis to see history here.
            </div>""",
            unsafe_allow_html=True,
        )
    else:
        for run in runs:
            ticker_r = run.get("ticker", "Unknown")
            ts = run.get("timestamp", "")[:16].replace("T", " ")
            confidence_r = run.get("confidence", 0.0)
            thesis_r = run.get("trade_thesis", "")
            action_match_r = re.search(
                r"\*\*ACTION\*\*:\s*(BUY|SELL|HOLD)", thesis_r, re.IGNORECASE
            )
            action_r = action_match_r.group(1).upper() if action_match_r else "HOLD"

            if action_r == "BUY":
                badge_color = COLORS["green"]
            elif action_r == "SELL":
                badge_color = COLORS["red"]
            else:
                badge_color = COLORS["amber"]

            n_points = run.get("stock_data_summary", {}).get("n_points", "—")
            latest_close = run.get("stock_data_summary", {}).get("latest_close")
            price_str = f"₹{latest_close:.2f}" if latest_close else "—"

            with st.expander(
                f"{ticker_r}  ·  {ts}  ·  {action_r}  ·  {confidence_r:.0%} confidence"
            ):
                col_a, col_b = st.columns([2, 1])
                with col_a:
                    st.markdown(thesis_r[:600] + ("…" if len(thesis_r) > 600 else ""))
                with col_b:
                    st.metric("Action", action_r)
                    st.metric("Confidence", f"{confidence_r:.0%}")
                    st.metric("Data Points", n_points)
                    st.metric("Latest Close", price_str)

                # Download from history
                md_report = run_to_markdown(run)
                st.download_button(
                    "⬇️ Download Report",
                    data=md_report,
                    file_name=f"synthetix_{ticker_r.replace('.','_')}_{ts.replace(' ','_').replace(':','')}.md",
                    mime="text/markdown",
                    key=f"dl_{run.get('_filename', ts)}",
                )
