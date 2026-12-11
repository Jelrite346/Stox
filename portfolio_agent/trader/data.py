"""Market data via yfinance. Delayed data: fine for paper trading, not for live fills."""
from __future__ import annotations

from datetime import date, datetime
from typing import Protocol

import pandas as pd

from .limits import Limits
from .models import Contract, Snapshot


class DataSource(Protocol):
    def snapshot(self, symbol: str, limits: Limits, now: datetime) -> Snapshot: ...
    def quotes(self, symbol: str, expiry: str) -> dict[str, tuple[float, float]]:
        """contract symbol -> (bid, ask)"""


def _rsi(close: pd.Series, n: int = 14) -> float | None:
    d = close.diff()
    gain = d.clip(lower=0).rolling(n).mean()
    loss = (-d.clip(upper=0)).rolling(n).mean()
    if len(close) <= n or pd.isna(loss.iloc[-1]):
        return None
    if loss.iloc[-1] == 0:
        return 100.0
    return float(100 - 100 / (1 + gain.iloc[-1] / loss.iloc[-1]))


class YahooData:
    def snapshot(self, symbol: str, limits: Limits, now: datetime) -> Snapshot:
        import yfinance as yf

        t = yf.Ticker(symbol)
        bars = t.history(period="5d", interval="5m")
        if bars.empty:
            raise RuntimeError(f"{symbol}: no intraday data")
        last_day = bars.index[-1].date()
        today = bars[bars.index.date == last_day]
        earlier = bars[bars.index.date < last_day]
        prev_close = float(earlier["Close"].iloc[-1]) if not earlier.empty else None
        spot = float(today["Close"].iloc[-1])
        vol = today["Volume"].sum()
        vwap = (
            float(((today.High + today.Low + today.Close) / 3 * today.Volume).sum() / vol)
            if vol > 0
            else None
        )
        snap = Snapshot(
            symbol=symbol,
            as_of=bars.index[-1].to_pydatetime(),
            spot=spot,
            prev_close=prev_close,
            day_change_pct=(spot / prev_close - 1) * 100 if prev_close else None,
            vwap=vwap,
            rsi14=_rsi(bars["Close"]),
            day_high=float(today["High"].max()),
            day_low=float(today["Low"].min()),
            expiry=None,
            dte=None,
        )
        # Nearest expiry on or after today.
        expiries = [e for e in t.options if date.fromisoformat(e) >= now.date()]
        if not expiries:
            return snap
        exp = expiries[0]
        dte = (date.fromisoformat(exp) - now.date()).days
        if dte > limits.max_dte:
            return snap
        snap.expiry, snap.dte = exp, dte
        chain = t.option_chain(exp)
        for kind, df in (("call", chain.calls), ("put", chain.puts)):
            band = df[(df.strike >= spot * 0.97) & (df.strike <= spot * 1.03)]
            for r in band.itertuples():
                bid, ask = float(r.bid or 0), float(r.ask or 0)
                oi = int(r.openInterest) if pd.notna(r.openInterest) else 0
                if bid <= 0 or ask <= bid or oi < limits.min_open_interest:
                    continue
                snap.contracts.append(
                    Contract(
                        r.contractSymbol, kind, float(r.strike), bid, ask,
                        float(r.impliedVolatility or 0),
                        int(r.volume) if pd.notna(r.volume) else 0, oi,
                    )
                )
        return snap

    def quotes(self, symbol: str, expiry: str) -> dict[str, tuple[float, float]]:
        import yfinance as yf

        chain = yf.Ticker(symbol).option_chain(expiry)
        out = {}
        for df in (chain.calls, chain.puts):
            for r in df.itertuples():
                out[r.contractSymbol] = (float(r.bid or 0), float(r.ask or 0))
        return out
