"""Hard risk limits. Enforced in code; the LLM cannot change them."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import time

MULTIPLIER = 100  # shares per option contract


@dataclass(frozen=True)
class Limits:
    bankroll: float = 50.0
    symbols: tuple[str, ...] = ("AMD", "SPY")
    structures: tuple[str, ...] = ("long_call", "long_put", "call_debit_spread", "put_debit_spread")
    max_loss_pct_per_trade: float = 0.50   # of bankroll; debit paid is the max loss
    daily_loss_pct: float = 0.50           # halt new entries after losing this much in a day
    max_open_positions: int = 1
    max_trades_per_day: int = 4
    max_dte: int = 2
    max_leg_spread_pct: float = 0.25       # (ask-bid)/mid per leg
    min_open_interest: int = 100
    take_profit_pct: float = 0.50          # exit at +50% of debit
    stop_loss_pct: float = 0.40            # exit at -40% of debit
    entry_start: time = time(9, 45)
    entry_cutoff: time = time(15, 0)
    force_close: time = time(15, 45)       # all positions flat by this time (ET)
    max_data_age_min: int = 15

    @property
    def max_loss_per_trade(self) -> float:
        return self.bankroll * self.max_loss_pct_per_trade

    @property
    def daily_loss_limit(self) -> float:
        return self.bankroll * self.daily_loss_pct
