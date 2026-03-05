# Synthetix Alpha

> **Autonomous Multi-Agent Investment Committee** — three AI agents debate live market data and produce a structured Trade Thesis with confidence scoring.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/orchestration-LangGraph-green.svg)](https://github.com/langchain-ai/langgraph)
[![Ollama](https://img.shields.io/badge/LLM-Ollama-orange.svg)](https://ollama.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Architecture

```
START → [Fetch Data] → [Macro Agent] → [Quant Agent] → [Consensus Agent] → END
           yfinance       RAG + LLM      GARCH/MC/Z       Deliberation
```

| Agent | Role | Tools |
|-------|------|-------|
| **Macro Agent** | RAG news & macro sentiment | numpy vector store, Ollama LLM |
| **Quant Agent** | Statistical risk modelling | GARCH(1,1), GJR-GARCH, Monte Carlo VaR, Z-score |
| **Consensus Agent** | Thesis generation & action | Ollama LLM (deliberation) |

---

## Mathematical Models

| Model | Description |
|-------|-------------|
| **GARCH(1,1)** | σ²ₜ = ω + α·ε²ₜ₋₁ + β·σ²ₜ₋₁ |
| **GJR-GARCH** | Asymmetric with leverage term γ for negative shocks |
| **Monte Carlo VaR** | GBM simulation → 95th / 99th percentile loss |
| **Z-Score** | Normalised deviation of latest return |

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| LLM | **Ollama** (local — llama3, mistral, gemma, etc.) |
| Orchestration | **LangGraph** StateGraph |
| Vector Store | numpy + sentence-transformers (local, no server needed) |
| Market Data | yfinance (NSE / BSE) |
| Math | `arch`, `numpy`, `scipy` |
| Dashboard | Streamlit + Plotly |

---

## Quick Start

### Prerequisites
- Python **3.10+**
- [Ollama](https://ollama.com) installed and running

### Setup

```bash
# Clone and install
git clone https://github.com/RudraTrivedi2001/synthetix-alpha.git
cd synthetix-alpha
pip install -r requirements.txt

# Pull an Ollama model
ollama pull llama3

# Configure environment
cp .env.example .env       # edit if needed
```

### Run

```bash
# Health check (recommended first run)
python scripts/health_check.py

# CLI analysis
python run.py RELIANCE.NS
python run.py TCS.NS --period 6mo

# Dashboard (http://localhost:8501)
streamlit run dashboard/app.py

# Tests
python -m pytest tests/ -v
```

### Windows convenience (`make.bat`)

```bat
make.bat install            # pip install -r requirements.txt
make.bat health             # preflight check
make.bat run TICKER=TCS.NS  # CLI
make.bat dashboard          # launch UI
make.bat test               # run all tests
make.bat clean              # remove cache & logs
```

---

## Project Structure

```
synthetix-alpha/
├── agents/
│   ├── state.py              # Shared AgentState TypedDict
│   ├── macro_agent.py        # RAG + Ollama macro sentiment
│   ├── quant_agent.py        # GARCH / Monte Carlo / Z-score
│   ├── consensus_agent.py    # Trade thesis with confidence
│   └── graph.py              # LangGraph pipeline
├── models/
│   ├── garch.py              # GARCH & GJR-GARCH volatility
│   ├── monte_carlo.py        # Monte Carlo VaR / GBM
│   └── zscore.py             # Z-score analysis
├── data/
│   ├── fetcher.py            # yfinance + numpy vector store
│   └── seed_news.json        # Curated macro news for RAG
├── core/
│   ├── logging.py            # Rotating file + console logger
│   ├── validators.py         # Ticker & period validation
│   └── history.py            # Run persistence & export
├── dashboard/
│   ├── app.py                # Streamlit UI (tabs, download, history)
│   └── components.py         # Reusable Plotly charts & styled cards
├── scripts/
│   └── health_check.py       # System preflight check
├── tests/
│   ├── test_models.py        # GARCH / MC / Z-score unit tests
│   ├── test_fetcher.py       # VectorStore & yfinance tests
│   └── test_validators_history.py  # Validation & history tests
├── config.py                 # Centralised settings (frozen dataclass)
├── run.py                    # CLI entry point
├── pyproject.toml            # Packaging & pytest config
├── make.bat                  # Windows convenience targets
├── requirements.txt
└── .env.example
```

---

## Configuration

Copy `.env.example` → `.env` and adjust:

```ini
OLLAMA_MODEL=llama3
OLLAMA_BASE_URL=http://localhost:11434
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
DEFAULT_SYMBOLS=RELIANCE.NS,HDFCBANK.NS,TCS.NS
DEFAULT_PERIOD=1y
LOG_LEVEL=INFO
MC_PATHS=10000
MC_HORIZON_DAYS=10
MC_CONFIDENCE_LEVEL=0.95
UI_BULLISH_COLOR=#00FF41
UI_BEARISH_COLOR=#FF3131
UI_NEUTRAL_COLOR=#808080
```

> **Note:** `DEFAULT_SYMBOLS` accepts a comma-separated list. An empty or unset value defaults to `[]` (no symbols pre-selected).

---

## Features

- **Production-grade**: retries + exponential back-off on all LLM calls, graceful `HOLD` fallback if Ollama is down
- **Risk-aware output**: structured JSON report with executive summary, quantitative snapshot, bull/bear case pillars, and a risk matrix
- **Analysis history**: every run saved to `runs/<date>_<ticker>.json`, browseable in the History tab
- **Export**: download each analysis as JSON or Markdown from the dashboard
- **Structured logging**: all events logged to `logs/synthetix.log` (5 MB rotating)
- **Zero cloud dependencies**: runs entirely locally with Ollama + yfinance cache
- **Custom dashboard theme**: compact dark UI with gold AI-accent palette (`#D4AF37`), sentiment-coded green/red signals, and a semi-circle confidence gauge

---

## Dashboard UI

The Streamlit dashboard (`dashboard/app.py`) provides:

| Section | Description |
|---------|-------------|
| **Sidebar** | Ticker input, data period selector, Ollama model override, Monte Carlo controls |
| **Agent Traces** | Live streaming output from each agent as the pipeline runs |
| **Analytics** | Price history, GARCH conditional volatility, and Monte Carlo fan chart |
| **Trade Thesis** | Styled card with BUY / SELL / HOLD action, structured JSON report |
| **Confidence Gauge** | Semi-circle radial gauge (0–100%) with sentiment colour zones |
| **History tab** | Browse and download all past analyses |

---

## License

MIT © Rudra Trivedi
