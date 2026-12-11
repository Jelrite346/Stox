"""Holdings model and CSV loader."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Holding:
    ticker: str
    shares: float
    cost_basis: float  # per share
    target_weight: float | None = None  # fraction of portfolio, 0..1


def load_holdings(path: str | Path) -> list[Holding]:
    holdings: list[Holding] = []
    with open(path, newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            try:
                tw = (row.get("target_weight") or "").strip()
                h = Holding(
                    ticker=row["ticker"].strip().upper(),
                    shares=float(row["shares"]),
                    cost_basis=float(row["cost_basis"]),
                    target_weight=float(tw) if tw else None,
                )
            except (KeyError, ValueError) as e:
                raise ValueError(f"{path} line {i}: invalid row ({e})") from e
            if h.shares < 0 or h.cost_basis < 0:
                raise ValueError(f"{path} line {i}: negative shares or cost basis")
            if h.target_weight is not None and not 0 <= h.target_weight <= 1:
                raise ValueError(f"{path} line {i}: target_weight must be 0..1")
            holdings.append(h)
    if not holdings:
        raise ValueError(f"{path}: no holdings found")
    total = sum(h.target_weight or 0 for h in holdings)
    if total > 1.0001:
        raise ValueError(f"target weights sum to {total:.2f}, must be <= 1")
    return holdings
