# Changelog

All notable changes to Synthetix Alpha are documented here.  
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [2.4.0] — 2026-03-05

### Added
- **Dashboard design system** — new compact UI token spec: `2px` border-radius, `Inter` / `JetBrains Mono` fonts, and a curated dark palette (`#0B0E14` background, `#D4AF37` AI-accent gold, `#00C805` / `#FF3B30` sentiment signals).
- **`parse_hex_to_rgba` helper** in `dashboard/components.py` — robust hex parsing supporting `#RRGGBB` and `#RGB` formats with a safe fallback; replaces all inline `int(hex[...], 16)` calls.
- **Data table CSS spec** — `stDataFrame` elements now styled with `#1C212B` header background, `28px` row height, and monospace font.
- **Semi-circle confidence gauge** — `render_confidence_gauge` updated to `shape="angular"` with visible tick labels, a `0.3` bar thickness, and sentiment-coded step zones using the new palette.
- **`text_muted` key added to COLORS** — resolves `KeyError` for components referencing the muted text shade.

### Changed
- **`config.py` `default_symbols`** — type hint updated `list` → `list[str]`; `default_factory` now returns `[]` for empty/unset `DEFAULT_SYMBOLS` env var instead of `['']`.
- **`pyproject.toml` version** — `"2.4.0-stable"` → `"2.4.0"` (PEP 440 compliant).
- **Dashboard imports** — `streamlit`, `plotly.graph_objects`, and `numpy` now explicitly imported at the top of `dashboard/components.py` (previously relied on caller importing them first, causing `NameError`).
- **All emojis removed** from dashboard UI labels, sidebar headings, button text, tab names, agent trace icons, and progress messages for a cleaner professional aesthetic.
- **Chart colors** — price, volatility, and Monte Carlo path fills now derived from `COLORS["ai_accent"]` via `parse_hex_to_rgba` instead of hardcoded teal rgba strings.
- **`_error_card` helper** — extracted `COLORS['sentiment_negative']` to a local variable to avoid invalid escaped-quote syntax inside f-strings.
- **`render_thesis_card`** — action badge no longer includes a coloured circle emoji; uses text-only color-coded label.

### Fixed
- `NameError: name 'st' is not defined` on cold import of `dashboard/components.py`.
- `SyntaxError` at `app.py:109` caused by `\\'` escape sequences injected by automated emoji-removal script.
- `st.info(..., icon=None)` — `icon` keyword removed (Streamlit does not accept `None`).
- `page_icon="Synthetix"` — removed invalid multi-character string (Streamlit requires single emoji or URL).
- Gauge steps and thesis card colors now consistently reference the new semantic palette keys (`sentiment_positive`, `sentiment_negative`, `ai_accent`) rather than the old `green` / `red` / `amber` aliases.

---

## [2.3.0] — 2026-02-28

### Added
- Structured JSON report schema with `executive_summary`, `quantitative_analysis`, `investment_pillars`, `risk_matrix`, and `report_metadata` sections.
- Safe type coercion for all numeric fields in the report schema.
- Nested-brace-aware JSON extraction in the Consensus Agent.
- Confidence score calculation hardened against `None` and non-numeric values.

### Fixed
- Sensitive LLM error messages no longer propagated to user-facing output.
- Report schema docstring corrected to match actual field names.

---

## [1.0.0] — 2026-01-25

### Added
- Initial production release of Synthetix Alpha.
- Three-agent LangGraph pipeline: Macro Agent (RAG + Ollama), Quant Agent (GARCH / Monte Carlo / Z-score), Consensus Agent.
- Streamlit dashboard with glassmorphism dark theme, Plotly charts, history tab, and JSON/Markdown export.
- `config.py` frozen dataclass with full `.env` override support.
- `core/history.py` run persistence, `core/validators.py` ticker validation, `core/logging.py` rotating logger.
- `scripts/health_check.py` preflight system check.
- 23 unit tests covering models, data fetching, validation, and history.
- Windows `make.bat` convenience targets.
