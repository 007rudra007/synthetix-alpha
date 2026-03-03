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
    Saves the structured `report` dict if available, otherwise falls back to flat fields.
    Returns the path of the saved file.
    """
    runs_dir = _runs_dir()
    filename = _run_filename(ticker)
    path = runs_dir / filename

    report = result_state.get("report")

    if report:
        # Use the canonical structured report as the primary payload
        payload = report.copy()
        # Attach raw analyses for debugging
        payload["_raw"] = {
            "macro_analysis": result_state.get("macro_analysis", ""),
            "quant_analysis": result_state.get("quant_analysis", ""),
        }
    else:
        # Fallback for runs without structured report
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
    # Structured report format
    if "report_metadata" in run:
        meta = run.get("report_metadata", {})
        ex = run.get("executive_summary", {})
        quant = run.get("quantitative_analysis", {})
        pillars = run.get("investment_pillars", {})
        risk = run.get("risk_matrix", {})
        raw = run.get("_raw", {})

        bull = "\n".join(
            f"- **{b.get('factor','')}**: {b.get('description','')}"
            for b in pillars.get("bull_case", [])
        )
        bear = "\n".join(
            f"- **{b.get('risk_type','')}**: {b.get('impact','')}"
            for b in pillars.get("bear_case", [])
        )
        risks = "\n".join(f"- {r}" for r in risk.get("key_risks", []))
        mc = quant.get("monte_carlo_simulation", {})
        vol = quant.get("volatility", {})
        msent = quant.get("macro_sentiment", {})

        return f"""# Synthetix Alpha — Investment Report

**Ticker**: {meta.get('ticker', 'N/A')}
**Generated**: {meta.get('timestamp', 'N/A')}
**Analysis ID**: {meta.get('analysis_id', 'N/A')}
**Model**: {meta.get('model_version', 'N/A')}

---

## Executive Summary

| Field | Value |
|-------|-------|
| Action | **{ex.get('action','N/A')}** |
| Confidence | {ex.get('confidence_score', 0):.0%} |
| Position Sizing | {ex.get('position_sizing','N/A')} |

> {ex.get('thesis_statement', '')}

---

## Quantitative Analysis

| Metric | Value |
|--------|-------|
| Macro Sentiment | {msent.get('outlook','N/A')} ({msent.get('score',0)}/10) |
| GARCH Annual Vol | {vol.get('garch_annualised_pct',0):.2f}% |
| 95% VaR | {mc.get('var_95_pct',0):.2f}% |
| 99% VaR | {mc.get('var_99_pct',0):.2f}% |
| Z-Score | {vol.get('z_score',0):.3f} |
| MC Paths | {mc.get('paths',0):,} |
| Horizon | {mc.get('horizon_days',0)} days |
| Risk Level | {mc.get('risk_probability','N/A')} |

---

## Investment Pillars

### Bull Case
{bull if bull else '_None_'}

### Bear Case
{bear if bear else '_None_'}

---

## Risk Matrix

{risks if risks else '_None_'}

**Mitigation**: {risk.get('mitigation_notes', 'N/A')}

---

## Full Analyses

<details><summary>Macro Analysis</summary>

{raw.get('macro_analysis', 'N/A')}

</details>

<details><summary>Quantitative Analysis</summary>

```
{raw.get('quant_analysis', 'N/A')}
```

</details>
"""
    # Legacy flat format fallback
    return f"""# Synthetix Alpha — Investment Report

**Ticker**: {run.get('ticker', 'Unknown')}
**Generated**: {run.get('timestamp', '')}
**Confidence**: {run.get('confidence', 0.0):.0%}

---

## Trade Thesis

{run.get('trade_thesis', 'N/A')}

---

## Macro Analysis

{run.get('macro_analysis', 'N/A')}

---

## Quantitative Analysis

```
{run.get('quant_analysis', 'N/A')}
```
"""
