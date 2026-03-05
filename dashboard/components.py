"""
Reusable Streamlit components for the Synthetix Alpha dashboard.
"""

import sys
import os
import streamlit as st
import plotly.graph_objects as go
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import settings

# ═══════════════════════════════════════════════════════════════
# Color Palette  (TERMINAL_DARK theme — production spec v2.4.0)
# ═══════════════════════════════════════════════════════════════
COLORS = {
    "background": "#0B0E14",
    "card_surface": "#151921",
    "border": "#2A2F3A",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "sentiment_positive": "#00C805",
    "sentiment_negative": "#FF3B30",
    "ai_accent": "#D4AF37",
    # Legacy mappings
    "bg_dark": "#0B0E14",
    "bg_card": "#151921",
    "bg_card_hover": "#1A222D",
    "teal": "#D4AF37",
    "teal_light": "#D4AF37",
    "teal_glow": "rgba(212, 175, 55, 0.15)",
    "amber": "#D4AF37",
    "amber_muted": "#D4AF37",
    "red": "#FF3B30",
    "red_muted": "#FF3B30",
    "green": "#00C805",
    "green_muted": "#00C805",
    "neutral": settings.ui_neutral_color,
    "text_muted": "#64748B",
    "border_radius": "2px",
}



def parse_hex_to_rgba(hex_color: str, alpha: float = 1.0) -> str:
    """Parse a hex color string into an rgba string, supporting #RRGGBB and #RGB."""
    h = str(hex_color).lstrip('#')
    if len(h) == 3:
        h = ''.join(c + c for c in h)
    try:
        r, g, b = (int(h[i:i+2], 16) for i in (0, 2, 4))
    except (ValueError, IndexError):
        r, g, b = (128, 128, 128)  # Fallback for unrecognized formats
    return f"rgba({r}, {g}, {b}, {alpha})"


def inject_custom_css():
    """Inject premium dark-theme CSS with glassmorphism and animations."""
    st.markdown(
        f"""
        <style>
        /* ── Global ── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        .stApp {{
            background: linear-gradient(135deg, {COLORS['bg_dark']} 0%, #0F172A 50%, #0A0E17 100%);
            font-family: 'Inter', sans-serif;
            color: {COLORS['text_primary']};
        }}

        /* ── Sidebar ── */
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0F172A 0%, #111827 100%);
            border-right: 1px solid {COLORS['border']};
        }}

        [data-testid="stSidebar"] .stMarkdown h1,
        [data-testid="stSidebar"] .stMarkdown h2,
        [data-testid="stSidebar"] .stMarkdown h3 {{
            color: {COLORS['amber']} !important;
        }}

        /* ── Glass Cards ── */
        .glass-card {{
            background: rgba(17, 24, 39, 0.7);
            backdrop-filter: blur(20px);
            -webkit-backdrop-filter: blur(20px);
            border: 1px solid rgba(30, 41, 59, 0.5);
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 16px;
            transition: all 0.3s ease;
        }}

        .glass-card:hover {{
            border-color: {COLORS['teal']};
            box-shadow: 0 0 30px {COLORS['teal_glow']};
            transform: translateY(-2px);
        }}

        .glass-card h3 {{
            color: {COLORS['teal_light']} !important;
            font-weight: 600;
            margin-bottom: 12px;
            font-size: 1.1em;
        }}

        /* ── Buttons ── */
        .stButton > button {{
            background: linear-gradient(135deg, {COLORS['teal']} 0%, #1D9B92 100%) !important;
            color: #0E1F1F !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            padding: 12px 32px !important;
            font-size: 1rem !important;
            transition: all 0.3s ease !important;
            width: 100% !important;
        }}

        .stButton > button:hover {{
            background: linear-gradient(135deg, {COLORS['teal_light']} 0%, {COLORS['teal']} 100%) !important;
            box-shadow: 0 0 25px {COLORS['teal_glow']} !important;
            transform: translateY(-1px) !important;
        }}

        /* ── Inputs ── */
        .stTextInput > div > div > input {{
            background: {COLORS['bg_card']} !important;
            border: 1px solid {COLORS['border']} !important;
            color: {COLORS['text_primary']} !important;
            border-radius: 10px !important;
            font-family: 'JetBrains Mono', monospace !important;
        }}

        .stTextInput > div > div > input:focus {{
            border-color: {COLORS['teal']} !important;
            box-shadow: 0 0 15px {COLORS['teal_glow']} !important;
        }}

        /* ── Expanders ── */
        .streamlit-expanderHeader {{
            background: {COLORS['card_surface']} !important;
            border-radius: {COLORS['border_radius']} !important;
            border: 1px solid {COLORS['border']} !important;
            color: {COLORS['text_primary']} !important;
            padding: 8px !important;
        }}

        /* ── Metrics ── */
        [data-testid="stMetricValue"] {{
            color: {COLORS['ai_accent']} !important;
            font-family: 'JetBrains Mono', monospace !important;
        }}

        [data-testid="stMetricLabel"] {{
            color: {COLORS['text_secondary']} !important;
        }}

        /* ── Header ── */
        .main-header {{
            text-align: center;
            padding: 10px 0 20px 0;
        }}

        .main-header h1 {{
            color: {COLORS['ai_accent']};
            font-size: 2.2em;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 4px;
        }}

        .main-header p {{
            color: {COLORS['text_secondary']};
            font-size: 1.05em;
            font-weight: 400;
        }}

        /* ── Agent Trace Card ── */
        .agent-trace {{
            background: {COLORS['card_surface']};
            border-left: 3px solid {COLORS['ai_accent']};
            padding: 12px 16px;
            margin: 8px 0;
            border-radius: 0 {COLORS['border_radius']} {COLORS['border_radius']} 0;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.85em;
            color: {COLORS['text_secondary']};
            line-height: 1.6;
        }}

        /* ── Confidence Bar ── */
        .confidence-bar {{
            background: {COLORS['card_surface']};
            border-radius: {COLORS['border_radius']};
            padding: 3px;
            margin: 8px 0;
        }}

        /* ── Data Tables ── */
        [data-testid="stDataFrame"] table {{
            border-collapse: collapse;
        }}
        [data-testid="stDataFrame"] th {{
            background-color: #1C212B !important;
            color: {COLORS['text_primary']} !important;
        }}
        [data-testid="stDataFrame"] td, [data-testid="stDataFrame"] th {{
            padding: 4px 8px !important;
            height: 28px !important;
            border: 1px solid {COLORS['border']} !important;
            font-family: 'JetBrains Mono', monospace !important;
        }}

        /* ── Scrollbar ── */
        ::-webkit-scrollbar {{
            width: 6px;
        }}
        ::-webkit-scrollbar-track {{
            background: {COLORS['background']};
        }}
        ::-webkit-scrollbar-thumb {{
            background: {COLORS['border']};
            border-radius: 3px;
        }}
        ::-webkit-scrollbar-thumb:hover {{
            background: {COLORS['ai_accent']};
        }}

        /* ── Hide default streamlit elements ── */
        #MainMenu {{ visibility: hidden; }}
        footer {{ visibility: hidden; }}
        header {{ visibility: hidden; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header():
    """Render the main header with gradient title."""
    st.markdown(
        """
        <div class="main-header">
            <h1>Synthetix Alpha</h1>
            <p>Autonomous Multi-Agent Investment Committee</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_agent_trace(agent_name: str, content: str, icon: str = ""):
    """Render an agent trace box."""
    header_content = f"{icon} {agent_name}" if icon else agent_name
    st.markdown(
        f"""
        <div class="glass-card">
            <h3>{header_content}</h3>
            <div class="agent-trace">{content}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_confidence_gauge(confidence: float):
    """Render a Plotly gauge for the confidence score."""
    if confidence >= 0.7:
        bar_color = COLORS["sentiment_positive"]
        label = "HIGH"
    elif confidence >= 0.4:
        bar_color = COLORS["ai_accent"]
        label = "MODERATE"
    else:
        bar_color = COLORS["sentiment_negative"]
        label = "LOW"

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=confidence * 100,
            number={"suffix": "%", "font": {"size": 40, "color": COLORS["text_primary"]}},
            title={"text": f"Confidence: {label}", "font": {"size": 16, "color": COLORS["text_secondary"]}},
            gauge={
                "shape": "angular",
                "axis": {
                    "range": [0, 100],
                    "tickwidth": 1,
                    "tickcolor": COLORS["border"],
                    "dtick": 25,
                    "showticklabels": True,
                },
                "bar": {"color": bar_color, "thickness": 0.3},
                "bgcolor": COLORS["card_surface"],
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 40], "color": parse_hex_to_rgba(COLORS['sentiment_negative'], 0.15)},
                    {"range": [40, 70], "color": parse_hex_to_rgba(COLORS['ai_accent'], 0.15)},
                    {"range": [70, 100], "color": parse_hex_to_rgba(COLORS['sentiment_positive'], 0.15)},
                ],
                "threshold": {
                    "line": {"color": COLORS["text_primary"], "width": 3},
                    "thickness": 0.4,
                    "value": confidence * 100,
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=250,
        margin=dict(l=30, r=30, t=50, b=20),
        font={"family": "Inter"},
    )
    return fig


def render_price_chart(dates, close_prices, ticker):
    """Render a price history chart."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dates,
            y=close_prices,
            mode="lines",
            name="Close Price",
            line=dict(color=COLORS["ai_accent"], width=2),
            fill="tozeroy",
            fillcolor=parse_hex_to_rgba(COLORS["ai_accent"], 0.08),
            hovertemplate="₹%{y:.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"{ticker} — Price History",
            font=dict(size=16, color=COLORS["text_primary"]),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(30, 41, 59, 0.4)",
            color=COLORS["text_muted"],
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(30, 41, 59, 0.4)",
            color=COLORS["text_muted"],
            tickprefix="₹",
        ),
        height=350,
        margin=dict(l=10, r=10, t=50, b=10),
        font={"family": "Inter"},
        hovermode="x unified",
    )
    return fig


def render_volatility_chart(dates, cond_vol, ticker):
    """Render conditional volatility chart."""
    # Trim dates to match cond_vol length
    dates_trimmed = dates[-len(cond_vol):]

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=dates_trimmed,
            y=[v * 100 for v in cond_vol],
            mode="lines",
            name="Conditional Vol (%)",
            line=dict(color=COLORS["ai_accent"], width=2),
            fill="tozeroy",
            fillcolor=parse_hex_to_rgba(COLORS["ai_accent"], 0.08),
            hovertemplate="%{y:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"{ticker} — GARCH Conditional Volatility",
            font=dict(size=16, color=COLORS["text_primary"]),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            showgrid=True,
            gridcolor="rgba(30, 41, 59, 0.4)",
            color=COLORS["text_muted"],
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(30, 41, 59, 0.4)",
            color=COLORS["text_muted"],
            ticksuffix="%",
        ),
        height=300,
        margin=dict(l=10, r=10, t=50, b=10),
        font={"family": "Inter"},
        hovermode="x unified",
    )
    return fig


def render_monte_carlo_chart(mc_paths, S0, var_95, ticker, n_display=200):
    """Render Monte Carlo simulation fan chart."""
    fig = go.Figure()

    # Plot a subset of paths
    n_show = min(n_display, mc_paths.shape[0])
    for i in range(n_show):
        fig.add_trace(
            go.Scatter(
                y=mc_paths[i],
                mode="lines",
                line=dict(color=parse_hex_to_rgba(COLORS["ai_accent"], 0.06), width=0.5),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    # Percentile bands
    p5 = np.percentile(mc_paths, 5, axis=0)
    p50 = np.percentile(mc_paths, 50, axis=0)
    p95 = np.percentile(mc_paths, 95, axis=0)

    fig.add_trace(
        go.Scatter(
            y=p95,
            mode="lines",
            name="95th %ile",
            line=dict(color=COLORS["green"], width=1.5, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            y=p50,
            mode="lines",
            name="Median",
            line=dict(color=COLORS["teal_light"], width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            y=p5,
            mode="lines",
            name="5th %ile",
            line=dict(color=COLORS["red"], width=1.5, dash="dash"),
        )
    )

    # VaR line
    fig.add_hline(
        y=S0 - var_95,
        line_dash="dot",
        line_color=COLORS["red_muted"],
        annotation_text=f"95% VaR: ₹{S0 - var_95:.0f}",
        annotation_font_color=COLORS["red"],
    )

    fig.update_layout(
        title=dict(
            text=f"{ticker} — Monte Carlo Simulation (10-day)",
            font=dict(size=16, color=COLORS["text_primary"]),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="Trading Days",
            showgrid=True,
            gridcolor="rgba(30, 41, 59, 0.4)",
            color=COLORS["text_muted"],
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor="rgba(30, 41, 59, 0.4)",
            color=COLORS["text_muted"],
            tickprefix="₹",
        ),
        height=350,
        margin=dict(l=10, r=10, t=50, b=10),
        font={"family": "Inter"},
        legend=dict(
            bgcolor="rgba(17, 24, 39, 0.8)",
            bordercolor=COLORS["border"],
            font={"color": COLORS["text_secondary"]},
        ),
    )
    return fig


def render_thesis_card(thesis: str, action: str = "HOLD"):
    """Render the trade thesis in a styled card."""
    action_upper = action.upper()
    if "BUY" in action_upper:
        action_color = COLORS["sentiment_positive"]
    elif "SELL" in action_upper:
        action_color = COLORS["sentiment_negative"]
    else:
        action_color = COLORS["ai_accent"]

    # Format thesis text (replace markdown bold with HTML)
    formatted = thesis.replace("**", "<strong>", 1)
    while "**" in formatted:
        formatted = formatted.replace("**", "</strong>", 1)
        if "**" in formatted:
            formatted = formatted.replace("**", "<strong>", 1)
    formatted = formatted.replace("\n", "<br>")

    st.markdown(
        f"""
        <div class="glass-card" style="border-left: 4px solid {action_color};">
            <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 16px;">
                <span style="font-size: 1.4em; font-weight: 700; color: {action_color};">{action_upper}</span>
            </div>
            <div style="color: {COLORS['text_secondary']}; line-height: 1.7; font-size: 0.92em;">
                {formatted}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
