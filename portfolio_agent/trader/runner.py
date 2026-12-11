"""One trading cycle: mark positions, apply exits, ask the decider, validate, execute, log."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .broker import Broker
from .data import DataSource
from .decider import Decider
from .limits import MULTIPLIER, Limits
from .risk import Rejected, build_and_validate

ET = ZoneInfo("America/New_York")


def market_open(now: datetime) -> bool:
    # Does not know exchange holidays. Stale-data check below covers those days.
    return now.weekday() < 5 and now.replace(hour=9, minute=30, second=0).time() <= now.time() < now.replace(hour=16, minute=0, second=0).time()


def _mark(pos: dict, quotes: dict[str, tuple[float, float]]) -> tuple[float, float] | None:
    """Returns (mid value, conservative close credit) per share, or None if a quote is missing."""
    mid = credit = 0.0
    for l in pos["legs"]:
        q = quotes.get(l["contract"])
        if q is None:
            return None
        bid, ask = q
        mid += l["side"] * (bid + ask) / 2
        credit += bid if l["side"] > 0 else -ask
    return mid, credit


class Trader:
    def __init__(self, broker: Broker, data: DataSource, decider: Decider, limits: Limits,
                 log_path: str | Path = "decisions.jsonl", check_hours: bool = True):
        self.broker, self.data, self.decider, self.limits = broker, data, decider, limits
        self.log_path, self.check_hours = Path(log_path), check_hours

    def _log(self, rec: dict) -> None:
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def cycle(self, now: datetime | None = None) -> dict:
        now = now or datetime.now(ET)
        rec: dict = {"time": now.isoformat(), "events": []}
        ev = rec["events"]
        if self.check_hours and not market_open(now):
            rec["status"] = "market closed"
            self._log(rec)
            return rec

        # 1. Mark open positions and apply rule-based exits.
        quote_cache: dict[tuple[str, str], dict] = {}
        unrealized = 0.0
        position_views = []
        for pos in self.broker.positions():
            key = (pos["symbol"], pos["expiry"])
            try:
                if key not in quote_cache:
                    quote_cache[key] = self.data.quotes(*key)
                m = _mark(pos, quote_cache[key])
            except Exception as e:
                m = None
                ev.append(f"quote error {pos['id']}: {e}")
            expired = pos["expiry"] < now.date().isoformat()
            if m is None and not expired:
                ev.append(f"WARNING: cannot value position {pos['id']}")
                position_views.append({"id": pos["id"], "symbol": pos["symbol"], "structure": pos["structure"]})
                continue
            mid, credit = m if m else (0.0, 0.0)
            entry = pos["entry_debit"]
            pnl_pct = mid / entry - 1
            reason = None
            if expired:
                reason = "expired"
            elif now.time() >= self.limits.force_close or pos["opened_at"][:10] < now.date().isoformat():
                reason = "force close (end of day)"
            elif pnl_pct >= self.limits.take_profit_pct:
                reason = f"take profit {pnl_pct:+.0%}"
            elif pnl_pct <= -self.limits.stop_loss_pct:
                reason = f"stop loss {pnl_pct:+.0%}"
            if reason:
                r = self.broker.close(pos["id"], credit, reason, now)
                ev.append(f"CLOSED {pos['id']} {pos['symbol']} {pos['structure']}: {reason}, pnl ${r['pnl']:.2f}")
            else:
                unrealized += (mid - entry) * MULTIPLIER * pos["qty"]
                position_views.append({
                    "id": pos["id"], "symbol": pos["symbol"], "structure": pos["structure"],
                    "entry_debit": round(entry, 2), "mark_mid": round(mid, 2), "pnl_pct": round(pnl_pct, 3),
                    "legs": [f"{'long' if l['side'] > 0 else 'short'} {l['kind']} {l['strike']}" for l in pos["legs"]],
                })

        today = now.date().isoformat()
        closed_today = [c for c in self.broker.closed() if c["closed_at"][:10] == today]
        opened_today = [p for p in self.broker.positions() if p["opened_at"][:10] == today]
        trades_today = len(closed_today) + len(opened_today)
        pnl_today = sum(c["pnl"] for c in closed_today) + unrealized
        account = {"cash": round(self.broker.cash, 2), "pnl_today": round(pnl_today, 2), "trades_today": trades_today}
        rec["account"] = account

        # 2. Look for a new decision unless we are past the entry window or halted.
        if self.check_hours and not (self.limits.entry_start <= now.time() < self.limits.entry_cutoff):
            rec["status"] = "outside entry window"
        elif pnl_today <= -self.limits.daily_loss_limit:
            rec["status"] = "halted: daily loss limit"
        elif any(e.startswith("CLOSED") for e in ev):
            rec["status"] = "cooldown after exit"
        else:
            snaps = {}
            for sym in self.limits.symbols:
                try:
                    s = self.data.snapshot(sym, self.limits, now)
                except Exception as e:
                    ev.append(f"data error {sym}: {e}")
                    continue
                age = (now - s.as_of).total_seconds() / 60
                if self.check_hours and age > self.limits.max_data_age_min:
                    ev.append(f"stale data {sym}: {age:.0f} min old")
                    continue
                snaps[sym] = s
            rec["market"] = {k: {"spot": v.spot, "vwap": v.vwap, "rsi": v.rsi14, "contracts": len(v.contracts)} for k, v in snaps.items()}
            if not snaps:
                rec["status"] = "no usable data"
            else:
                try:
                    d = self.decider.decide(snaps, position_views, account)
                except Exception as e:
                    ev.append(f"decider error: {e}")
                    d = None
                rec["decision"] = vars(d) if d else None
                if d and d.action == "open":
                    try:
                        p = build_and_validate(
                            d, snaps, self.limits, now, cash=self.broker.cash,
                            open_positions=len(self.broker.positions()), trades_today=trades_today,
                            pnl_today=pnl_today, check_hours=self.check_hours,
                        )
                        pos = self.broker.open(p, now)
                        ev.append(f"OPENED {pos['id']} {p.symbol} {p.structure} debit ${p.debit:.2f} max loss ${p.max_loss:.2f}")
                    except Rejected as e:
                        ev.append(f"REJECTED: {e}")
                elif d and d.action == "close":
                    pos = next((p for p in self.broker.positions() if p["id"] == d.position_id), None)
                    m = _mark(pos, quote_cache.get((pos["symbol"], pos["expiry"]), {})) if pos else None
                    if m:
                        r = self.broker.close(pos["id"], m[1], f"decider: {d.reason}", now)
                        ev.append(f"CLOSED {pos['id']} by decider, pnl ${r['pnl']:.2f}")
                    else:
                        ev.append("REJECTED: close request for unknown or unpriced position")
                rec["status"] = "ok"
        self._log(rec)
        return rec
