"""
Input validation for tickers and analysis parameters.
"""

import re
from typing import Tuple

from core.logging import get_logger

log = get_logger(__name__)

VALID_PERIODS = {"1mo", "3mo", "6mo", "1y", "2y", "5y"}

# Yahoo Finance ticker pattern: letters/dots/hyphens, 1-10 chars
_TICKER_RE = re.compile(r"^[A-Z0-9][A-Z0-9.\-]{0,14}$", re.IGNORECASE)


class ValidationError(ValueError):
    """Raised when input fails validation."""
    pass


def validate_ticker(ticker: str) -> str:
    """
    Validate and normalise a Yahoo Finance ticker symbol.

    Raises:
        ValidationError: if ticker format is invalid or data unavailable.

    Returns:
        Normalised (uppercased, stripped) ticker string.
    """
    ticker = ticker.strip().upper()

    if not ticker:
        raise ValidationError("Ticker cannot be empty.")

    if not _TICKER_RE.match(ticker):
        raise ValidationError(
            f"Invalid ticker format: '{ticker}'. "
            "Expected format: RELIANCE.NS, TCS.NS, INFY.NS, etc."
        )

    # Lightweight connectivity check — fetch just 5 days
    try:
        import yfinance as yf
        hist = yf.download(ticker, period="5d", progress=False)
        if hist.empty:
            raise ValidationError(
                f"No data found for ticker '{ticker}'. "
                "Check the symbol and try again (use Yahoo Finance format, e.g. RELIANCE.NS)."
            )
    except ValidationError:
        raise
    except Exception as exc:
        raise ValidationError(
            f"Could not verify ticker '{ticker}': {exc}"
        ) from exc

    log.info(f"Ticker validated: {ticker}")
    return ticker


def validate_period(period: str) -> str:
    """
    Validate the data period string.

    Raises:
        ValidationError: if period is not in the allowed set.
    """
    period = period.strip().lower()
    if period not in VALID_PERIODS:
        raise ValidationError(
            f"Invalid period '{period}'. "
            f"Allowed: {sorted(VALID_PERIODS)}"
        )
    return period


def validate_inputs(ticker: str, period: str) -> Tuple[str, str]:
    """Convenience wrapper to validate both ticker and period."""
    return validate_ticker(ticker), validate_period(period)
