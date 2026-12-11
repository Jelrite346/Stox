"""Pure portfolio calculations. No network, no LLM."""
from __future__ import annotations

import math

import pandas as pd

from .portfolio import Holding

TRADING_DAYS = 252


def positions(holdings: list[Holding], prices: pd.DataFrame) -> pd.DataFrame:
    last = prices.iloc[-1]
    rows = []
    for h in holdings:
        price = float(last[h.ticker])
        value = h.shares * price
        cost = h.shares * h.cost_basis
        rows.append(
            {
                "ticker": h.ticker,
                "shares": h.shares,
                "price": price,
                "value": value,
                "cost": cost,
                "gain": value - cost,
                "gain_pct": (value / cost - 1) if cost else math.nan,
                "target_weight": h.target_weight,
            }
        )
    df = pd.DataFrame(rows)
    total = df["value"].sum()
    df["weight"] = df["value"] / total if total else 0.0
    return df


def risk_metrics(holdings: list[Holding], prices: pd.DataFrame) -> dict:
    tickers = [h.ticker for h in holdings]
    shares = pd.Series({h.ticker: h.shares for h in holdings})
    value_series = (prices[tickers] * shares).sum(axis=1)
    rets = value_series.pct_change().dropna()
    if rets.empty:
        raise ValueError("Not enough price history for risk metrics")
    ann_vol = float(rets.std() * math.sqrt(TRADING_DAYS))
    period_return = float(value_series.iloc[-1] / value_series.iloc[0] - 1)
    drawdown = value_series / value_series.cummax() - 1
    return {
        "period_days": len(value_series),
        "period_return": period_return,
        "annualized_volatility": ann_vol,
        "max_drawdown": float(drawdown.min()),
        "worst_day": float(rets.min()),
        "best_day": float(rets.max()),
    }


def flags(pos: pd.DataFrame, max_position: float = 0.25, drift_threshold: float = 0.05) -> list[str]:
    out = []
    for _, r in pos.iterrows():
        if r.weight > max_position:
            out.append(f"{r.ticker} is {r.weight:.1%} of portfolio (limit {max_position:.0%})")
        if pd.notna(r.target_weight) and abs(r.weight - r.target_weight) > drift_threshold:
            out.append(
                f"{r.ticker} drifted: {r.weight:.1%} vs target {r.target_weight:.1%}"
            )
    return out


def rebalance_plan(pos: pd.DataFrame, min_trade_value: float = 50.0) -> list[dict]:
    """Proposed trades to reach target weights. Whole shares only. Never executed."""
    total = pos["value"].sum()
    trades = []
    for _, r in pos.iterrows():
        if pd.isna(r.target_weight):
            continue
        delta_value = r.target_weight * total - r.value
        qty = int(delta_value / r.price)  # truncates toward zero
        if abs(qty * r.price) < min_trade_value:
            continue
        trades.append(
            {
                "ticker": r.ticker,
                "action": "BUY" if qty > 0 else "SELL",
                "shares": abs(qty),
                "approx_value": round(abs(qty * r.price), 2),
                "note": "Selling may realize taxable gains." if qty < 0 and r.gain > 0 else "",
            }
        )
    return sorted(trades, key=lambda t: t["action"] != "SELL")  # sells first
