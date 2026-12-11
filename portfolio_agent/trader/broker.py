"""Brokers. PaperBroker simulates fills at the conservative side of the quote."""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Protocol

from .limits import MULTIPLIER
from .models import Proposal


class Broker(Protocol):
    cash: float
    def positions(self) -> list[dict]: ...
    def closed(self) -> list[dict]: ...
    def open(self, p: Proposal, now: datetime) -> dict: ...
    def close(self, pos_id: str, credit: float, reason: str, now: datetime) -> dict: ...


class PaperBroker:
    def __init__(self, path: str | Path, bankroll: float):
        self.path = Path(path)
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
        else:
            self.state = {"start": bankroll, "cash": bankroll, "positions": [], "closed": []}
            self._save()

    @property
    def cash(self) -> float:
        return self.state["cash"]

    def _save(self) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.path)

    def positions(self) -> list[dict]:
        return list(self.state["positions"])

    def closed(self) -> list[dict]:
        return list(self.state["closed"])

    def open(self, p: Proposal, now: datetime) -> dict:
        cost = p.debit * MULTIPLIER * p.qty
        if cost > self.cash + 1e-9:
            raise RuntimeError("insufficient cash")
        pos = {
            "id": uuid.uuid4().hex[:8],
            "symbol": p.symbol, "structure": p.structure, "expiry": p.expiry, "qty": p.qty,
            "legs": [vars(l) for l in p.legs],
            "entry_debit": p.debit, "opened_at": now.isoformat(), "rationale": p.rationale,
        }
        self.state["cash"] -= cost
        self.state["positions"].append(pos)
        self._save()
        return pos

    def close(self, pos_id: str, credit: float, reason: str, now: datetime) -> dict:
        pos = next(p for p in self.state["positions"] if p["id"] == pos_id)
        credit = max(credit, 0.0)
        pnl = (credit - pos["entry_debit"]) * MULTIPLIER * pos["qty"]
        self.state["cash"] += credit * MULTIPLIER * pos["qty"]
        self.state["positions"].remove(pos)
        rec = {**pos, "closed_at": now.isoformat(), "exit_credit": credit, "pnl": pnl, "exit_reason": reason}
        self.state["closed"].append(rec)
        self._save()
        return rec


class RobinhoodBroker:
    """Placeholder. Live trading is intentionally not implemented.

    Wiring this to Robinhood's agentic MCP server requires confirming options support,
    your explicit sign-off, and a review of this class. Until then it refuses to run.
    """

    def __init__(self, *a, **k):
        raise NotImplementedError("Live Robinhood trading is disabled. Use the paper broker.")
