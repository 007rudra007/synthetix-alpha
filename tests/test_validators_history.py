"""
Tests for core/validators.py and core/history.py.
"""

import json
import pytest
from pathlib import Path


class TestValidators:
    """Tests for input validation."""

    def test_validate_period_valid(self):
        from core.validators import validate_period
        assert validate_period("1y") == "1y"
        assert validate_period("  6mo  ") == "6mo"
        assert validate_period("2y") == "2y"

    def test_validate_period_invalid(self):
        from core.validators import validate_period, ValidationError
        with pytest.raises(ValidationError, match="Invalid period"):
            validate_period("5years")
        with pytest.raises(ValidationError):
            validate_period("")

    def test_validate_ticker_format_invalid(self):
        from core.validators import validate_ticker, ValidationError
        # Empty ticker
        with pytest.raises(ValidationError, match="cannot be empty"):
            validate_ticker("   ")
        # Badly formatted ticker (spaces in name)
        with pytest.raises(ValidationError, match="Invalid ticker format"):
            validate_ticker("THIS IS INVALID TICKER WITH SPACES")

    def test_validate_ticker_format_valid_no_network(self):
        """Test format validation only (mock yfinance)."""
        from unittest.mock import patch, MagicMock
        import pandas as pd
        from core.validators import validate_ticker

        mock_hist = MagicMock()
        mock_hist.empty = False
        with patch("yfinance.download", return_value=mock_hist):
            result = validate_ticker("reliance.ns")
            assert result == "RELIANCE.NS"  # should be uppercased


class TestHistory:
    """Tests for core/history.py."""

    def _make_result_state(self):
        return {
            "macro_analysis": "Bullish macro backdrop with strong GDP growth.",
            "quant_analysis": "GARCH vol 17%. VaR 95%: ₹82.",
            "trade_thesis": "**ACTION**: BUY\n**CONFIDENCE**: 0.85\n**THESIS SUMMARY**: Strong buy.",
            "confidence": 0.85,
            "stock_data": {"close": [1393.90], "returns": [0.005], "log_returns": [0.005], "dates": []},
        }

    def test_save_run_creates_file(self, tmp_path, monkeypatch):
        from core import history
        monkeypatch.setattr(history, "_runs_dir", lambda: tmp_path)

        path = history.save_run("RELIANCE.NS", self._make_result_state())
        assert path.exists()
        assert path.suffix == ".json"

        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["ticker"] == "RELIANCE.NS"
        assert data["confidence"] == 0.85

    def test_load_recent_runs_returns_list(self, tmp_path, monkeypatch):
        from core import history
        monkeypatch.setattr(history, "_runs_dir", lambda: tmp_path)

        # No runs initially
        assert history.load_recent_runs() == []

        # Save two runs
        history.save_run("TCS.NS", self._make_result_state())
        history.save_run("INFY.NS", self._make_result_state())

        runs = history.load_recent_runs(n=10)
        assert len(runs) == 2
        assert all("ticker" in r for r in runs)

    def test_load_recent_runs_sorted_newest_first(self, tmp_path, monkeypatch):
        import time
        from core import history
        monkeypatch.setattr(history, "_runs_dir", lambda: tmp_path)

        history.save_run("FIRST.NS", self._make_result_state())
        time.sleep(0.01)  # ensure different timestamp
        history.save_run("SECOND.NS", self._make_result_state())

        runs = history.load_recent_runs(n=10)
        # Most recent first
        tickers = [r["ticker"] for r in runs]
        assert tickers.index("SECOND.NS") < tickers.index("FIRST.NS")

    def test_run_to_markdown_contains_key_fields(self, tmp_path, monkeypatch):
        from core import history
        monkeypatch.setattr(history, "_runs_dir", lambda: tmp_path)

        state = self._make_result_state()
        md = history.run_to_markdown(state)

        assert "Trade Thesis" in md
        assert "Macro Analysis" in md
        assert "Quantitative Analysis" in md
