"""Turns a Decision into a validated Proposal, or rejects it. Pure code, no LLM."""
from __future__ import annotations

from datetime import datetime

from .limits import Limits
from .models import Decision, Leg, Proposal, Snapshot

KIND = {"long_call": "call", "call_debit_spread": "call", "long_put": "put", "put_debit_spread": "put"}


class Rejected(Exception):
    pass


def _leg(snap: Snapshot, kind: str, strike: float | None, side: int) -> Leg:
    if strike is None:
        raise Rejected("missing strike")
    c = snap.find(kind, strike)
    if c is None:
        raise Rejected(f"{kind} {strike} is not in the candidate list")
    return Leg(c.contract, kind, c.strike, side, c.bid, c.ask)


def build_and_validate(
    d: Decision,
    snaps: dict[str, Snapshot],
    limits: Limits,
    now: datetime,
    *,
    cash: float,
    open_positions: int,
    trades_today: int,
    pnl_today: float,
    check_hours: bool = True,
) -> Proposal:
    if d.symbol not in limits.symbols or d.symbol not in snaps:
        raise Rejected(f"symbol {d.symbol} not allowed")
    if d.structure not in limits.structures:
        raise Rejected(f"structure {d.structure} not allowed")
    if pnl_today <= -limits.daily_loss_limit:
        raise Rejected(f"daily loss limit hit ({pnl_today:.2f})")
    if open_positions >= limits.max_open_positions:
        raise Rejected("max open positions reached")
    if trades_today >= limits.max_trades_per_day:
        raise Rejected("max trades per day reached")
    if check_hours and not (limits.entry_start <= now.time() < limits.entry_cutoff):
        raise Rejected("outside entry window")

    snap = snaps[d.symbol]
    if snap.expiry is None or snap.dte is None:
        raise Rejected("no eligible expiry")
    kind = KIND[d.structure]
    legs = [_leg(snap, kind, d.long_strike, +1)]
    if d.structure.endswith("debit_spread"):
        short = _leg(snap, kind, d.short_strike, -1)
        # Short leg must be further out of the money, which is what makes the loss defined.
        further = short.strike > legs[0].strike if kind == "call" else short.strike < legs[0].strike
        if not further:
            raise Rejected("short strike must be further OTM than long strike")
        legs.append(short)
    elif d.short_strike is not None:
        raise Rejected("single-leg structure cannot have a short strike")

    for l in legs:
        c = snap.find(l.kind, l.strike)
        if c.spread_pct > limits.max_leg_spread_pct:
            raise Rejected(f"{l.contract} bid-ask spread {c.spread_pct:.0%} too wide")

    p = Proposal(d.symbol, d.structure, snap.expiry, snap.dte, legs, d.reason)
    if p.debit <= 0:
        raise Rejected(f"non-positive debit {p.debit:.2f}")
    if p.max_loss > limits.max_loss_per_trade + 1e-9:
        raise Rejected(f"max loss ${p.max_loss:.2f} exceeds per-trade limit ${limits.max_loss_per_trade:.2f}")
    if p.max_loss > cash + 1e-9:
        raise Rejected(f"cost ${p.max_loss:.2f} exceeds cash ${cash:.2f}")
    return p
