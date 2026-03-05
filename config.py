"""
Centralised configuration for Synthetix Alpha.
All settings are read from environment variables (via .env).
Version: 2.4.0-stable
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# Always load the .env from project root
_ROOT = Path(__file__).parent
load_dotenv(_ROOT / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    # ── LLM ─────────────────────────────────────
    ollama_model: str = field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3")
    )
    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    llm_temperature: float = field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.3"))
    )
    llm_timeout: int = field(
        default_factory=lambda: int(os.getenv("LLM_TIMEOUT", "120"))
    )
    llm_max_retries: int = field(
        default_factory=lambda: int(os.getenv("LLM_MAX_RETRIES", "3"))
    )

    # ── Embeddings ───────────────────────────────
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        )
    )

    # ── Data / Market ────────────────────────────
    default_period: str = field(
        default_factory=lambda: os.getenv("DEFAULT_PERIOD", "1y")
    )
    default_symbols: list[str] = field(
        default_factory=lambda: [] if not (val := os.getenv("DEFAULT_SYMBOLS", "RELIANCE.NS,HDFCBANK.NS,TCS.NS")) or not val.strip() else [s.strip() for s in val.split(",") if s.strip()]
    )

    # ── Monte Carlo ──────────────────────────────
    mc_paths: int = field(
        default_factory=lambda: int(os.getenv("MC_PATHS", "50000"))
    )
    mc_horizon_days: int = field(
        default_factory=lambda: int(os.getenv("MC_HORIZON_DAYS", "10"))
    )
    mc_confidence_level: float = field(
        default_factory=lambda: float(os.getenv("MC_CONFIDENCE_LEVEL", "0.95"))
    )
    mc_seed: int = field(
        default_factory=lambda: int(os.getenv("MC_SEED", "42"))
    )

    # ── Risk Management ──────────────────────────
    max_position_size_pct: float = field(
        default_factory=lambda: float(os.getenv("MAX_POSITION_SIZE_PCT", "10.0"))
    )
    global_stop_loss_pct: float = field(
        default_factory=lambda: float(os.getenv("GLOBAL_STOP_LOSS_PCT", "2.5"))
    )
    leverage_ceiling: float = field(
        default_factory=lambda: float(os.getenv("LEVERAGE_CEILING", "1.0"))
    )
    volatility_halt_enabled: bool = field(
        default_factory=lambda: os.getenv("VOLATILITY_HALT_ENABLED", "true").lower() == "true"
    )
    sentiment_score_min: float = field(
        default_factory=lambda: float(os.getenv("SENTIMENT_SCORE_MIN", "2.0"))
    )
    sentiment_score_max: float = field(
        default_factory=lambda: float(os.getenv("SENTIMENT_SCORE_MAX", "9.0"))
    )

    # ── UI Preferences ───────────────────────────
    ui_currency: str = field(
        default_factory=lambda: os.getenv("UI_CURRENCY", "INR")
    )
    ui_timezone: str = field(
        default_factory=lambda: os.getenv("UI_TIMEZONE", "Asia/Kolkata")
    )
    ui_bullish_color: str = field(
        default_factory=lambda: os.getenv("UI_BULLISH_COLOR", "#00FF41")
    )
    ui_bearish_color: str = field(
        default_factory=lambda: os.getenv("UI_BEARISH_COLOR", "#FF3131")
    )
    ui_neutral_color: str = field(
        default_factory=lambda: os.getenv("UI_NEUTRAL_COLOR", "#808080")
    )

    # ── Paths ─────────────────────────────────────
    project_root: Path = field(default_factory=lambda: _ROOT)
    data_dir: Path = field(default_factory=lambda: _ROOT / "data")
    runs_dir: Path = field(default_factory=lambda: _ROOT / "runs")
    logs_dir: Path = field(default_factory=lambda: _ROOT / "logs")
    cache_dir: Path = field(default_factory=lambda: _ROOT / "data" / "cache")

    # ── Logging ───────────────────────────────────
    log_level: str = field(
        default_factory=lambda: os.getenv("LOG_LEVEL", "INFO")
    )

    # ── Version / System ─────────────────────────
    version: str = "2.4.0-stable"
    system_id: str = field(
        default_factory=lambda: os.getenv("SYSTEM_ID", "SYNTH-ALPHA-01")
    )


# Singleton — import this everywhere
settings = Settings()

# Ensure directories exist
settings.runs_dir.mkdir(exist_ok=True)
settings.logs_dir.mkdir(exist_ok=True)
settings.cache_dir.mkdir(parents=True, exist_ok=True)
