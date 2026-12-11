"""Market data providers. The agent depends only on the MarketData protocol."""
from __future__ import annotations

from typing import Protocol

import pandas as pd


class MarketData(Protocol):
    def history(self, tickers: list[str], days: int = 252) -> pd.DataFrame:
        """Daily closing prices; columns are tickers, index is dates."""


class YahooMarketData:
    def history(self, tickers: list[str], days: int = 252) -> pd.DataFrame:
        import yfinance as yf

        # Request extra calendar days to cover weekends and holidays.
        data = yf.download(
            tickers,
            period=f"{int(days * 1.6)}d",
            auto_adjust=True,
            progress=False,
        )
        if data.empty:
            raise RuntimeError("No price data returned. Check tickers and network.")
        close = data["Close"]
        if isinstance(close, pd.Series):
            close = close.to_frame(tickers[0])
        close = close.dropna(how="all").ffill().tail(days)
        missing = [t for t in tickers if t not in close.columns]
        if missing:
            raise RuntimeError(f"No data for: {', '.join(missing)}")
        return close
