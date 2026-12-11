"""Tools exposed to the LLM. All are read-only; there is no trade execution."""
from __future__ import annotations

import json

from . import analytics
from .market import MarketData
from .portfolio import Holding

TOOL_SPECS = [
    {
        "name": "get_positions",
        "description": "Current positions: shares, price, value, gain/loss, weight, target weight.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "get_risk_metrics",
        "description": "Portfolio return, annualized volatility, max drawdown over a lookback window.",
        "input_schema": {
            "type": "object",
            "properties": {"days": {"type": "integer", "minimum": 20, "maximum": 1260, "default": 252}},
        },
    },
    {
        "name": "get_flags",
        "description": "Concentration and target-drift warnings.",
        "input_schema": {
            "type": "object",
            "properties": {
                "max_position": {"type": "number", "default": 0.25},
                "drift_threshold": {"type": "number", "default": 0.05},
            },
        },
    },
    {
        "name": "propose_rebalance",
        "description": "Proposed (not executed) trades to move to target weights.",
        "input_schema": {"type": "object", "properties": {}},
    },
]


class Toolbox:
    def __init__(self, holdings: list[Holding], market: MarketData):
        self.holdings = holdings
        self.market = market
        self.tickers = [h.ticker for h in holdings]

    def _pos(self):
        return analytics.positions(self.holdings, self.market.history(self.tickers, 5))

    def call(self, name: str, args: dict) -> str:
        try:
            if name == "get_positions":
                result = self._pos().round(4).to_dict("records")
            elif name == "get_risk_metrics":
                days = int(args.get("days", 252))
                result = analytics.risk_metrics(self.holdings, self.market.history(self.tickers, days))
            elif name == "get_flags":
                result = analytics.flags(
                    self._pos(),
                    float(args.get("max_position", 0.25)),
                    float(args.get("drift_threshold", 0.05)),
                )
            elif name == "propose_rebalance":
                result = analytics.rebalance_plan(self._pos())
            else:
                return json.dumps({"error": f"unknown tool {name}"})
            return json.dumps(result, default=str)
        except Exception as e:  # surface errors to the model instead of crashing
            return json.dumps({"error": str(e)})
