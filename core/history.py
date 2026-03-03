"""
Analysis history — save, load, and export past runs.
"""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from core.logging import get_logger

log = get_logger(__name__)


def _runs_dir() -> Path:
    from config import settings
    return settings.runs_dir


def _run_filename(ticker: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    safe = re.sub(r"[^\w]", "_", ticker)
    return f"{ts}_{safe}.json"


def save_run(ticker: str, result_state: dict) -> Path:
    """
    Persist a completed analysis run to disk as JSON.

    Returns the path of the saved file.
    """
    runs_dir = _runs_dir()
    filename = _run_filename(ticker)
    path = runs_dir / filename

    payload = {
        "ticker": ticker,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "macro_analysis": result_state.get("macro_analysis", ""),
        "quant_analysis": result_state.get("quant_analysis", ""),
        "trade_thesis": result_state.get("trade_thesis", ""),
        "confidence": result_state.get("confidence", 0.0),
        "stock_data_summary": {
            "n_points": len(result_state.get("stock_data", {}).get("close", [])),
            "latest_close": (
                result_state.get("stock_data", {}).get("close", [None])[-1]
            ),
        },
    }

    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    log.info(f"Run saved: {path}")
    return path


def load_recent_runs(n: int = 10) -> list[dict]:
    """
    Load the n most recent run summaries from disk.
    Returns a list of dicts sorted newest-first.
    """
    runs_dir = _runs_dir()
    files = sorted(runs_dir.glob("*.json"), reverse=True)[:n]

    runs = []
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                data = json.load(fh)
            data["_filename"] = f.name
            runs.append(data)
        except Exception as exc:
            log.warning(f"Could not read run file {f}: {exc}")

    return runs


def load_run(filename: str) -> Optional[dict]:
    """Load a single run by filename."""
    path = _runs_dir() / filename
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def run_to_markdown(run: dict) -> str:
    """Export a run dict to a human-readable Markdown report."""
    ts = run.get("timestamp", "Unknown")
    ticker = run.get("ticker", "Unknown")
    confidence = run.get("confidence", 0.0)
    thesis = run.get("trade_thesis", "N/A")
    macro = run.get("macro_analysis", "N/A")
    quant = run.get("quant_analysis", "N/A")

    return f"""# Synthetix Alpha — Investment Report

**Ticker**: {ticker}
**Generated**: {ts}
**Confidence**: {confidence:.0%}

---

## Trade Thesis

{thesis}

---

## Macro Analysis

{macro}

---

## Quantitative Analysis

```
{quant}
```
"""
