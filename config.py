"""
Centralised configuration for Synthetix Alpha.
All settings are read from environment variables (via .env).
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

    # ── Data ─────────────────────────────────────
    default_period: str = field(
        default_factory=lambda: os.getenv("DEFAULT_PERIOD", "1y")
    )
    mc_paths: int = field(
        default_factory=lambda: int(os.getenv("MC_PATHS", "10000"))
    )
    mc_horizon_days: int = field(
        default_factory=lambda: int(os.getenv("MC_HORIZON_DAYS", "10"))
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


# Singleton — import this everywhere
settings = Settings()

# Ensure directories exist
settings.runs_dir.mkdir(exist_ok=True)
settings.logs_dir.mkdir(exist_ok=True)
settings.cache_dir.mkdir(parents=True, exist_ok=True)
