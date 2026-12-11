from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from .limits import MULTIPLIER


@dataclass(frozen=True)
class Contract:
    contract: str  # OCC-style symbol, e.g. SPY261211C00600000
    kind: str      # "call" | "put"
    strike: float
    bid: float
    ask: float
    iv: float
    volume: int
    open_interest: int

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    @property
    def spread_pct(self) -> float:
        return (self.ask - self.bid) / self.mid if self.mid > 0 else float("inf")


@dataclass
class Snapshot:
    symbol: str
    as_of: datetime
    spot: float
    prev_close: float | None
    day_change_pct: float | None
    vwap: float | None
    rsi14: float | None
    day_high: float
    day_low: float
    expiry: str | None
    dte: int | None
    contracts: list[Contract] = field(default_factory=list)

    def find(self, kind: str, strike: float) -> Contract | None:
        for c in self.contracts:
            if c.kind == kind and abs(c.strike - strike) < 1e-6:
                return c
        return None

    def for_llm(self) -> dict:
        r = lambda x, n=2: None if x is None else round(x, n)
        return {
            "symbol": self.symbol,
            "as_of": self.as_of.isoformat(),
            "spot": r(self.spot),
            "prev_close": r(self.prev_close),
            "day_change_pct": r(self.day_change_pct),
            "vwap": r(self.vwap),
            "rsi14_5min": r(self.rsi14, 1),
            "day_high": r(self.day_high),
            "day_low": r(self.day_low),
            "expiry": self.expiry,
            "dte": self.dte,
            "contract_columns": ["kind", "strike", "bid", "ask", "iv", "volume", "open_interest"],
            "contracts": [
                [c.kind, c.strike, c.bid, c.ask, r(c.iv, 3), c.volume, c.open_interest]
                for c in self.contracts
            ],
        }


@dataclass(frozen=True)
class Leg:
    contract: str
    kind: str
    strike: float
    side: int  # +1 long, -1 short
    bid: float
    ask: float


@dataclass
class Proposal:
    symbol: str
    structure: str
    expiry: str
    dte: int
    legs: list[Leg]
    rationale: str = ""
    qty: int = 1

    @property
    def debit(self) -> float:
        """Conservative per-share entry cost: pay the ask on longs, receive the bid on shorts."""
        return sum(l.ask if l.side > 0 else -l.bid for l in self.legs)

    @property
    def max_loss(self) -> float:
        return self.debit * MULTIPLIER * self.qty


@dataclass(frozen=True)
class Decision:
    action: str  # "none" | "open" | "close"
    reason: str = ""
    symbol: str | None = None
    structure: str | None = None
    long_strike: float | None = None
    short_strike: float | None = None
    position_id: str | None = None
