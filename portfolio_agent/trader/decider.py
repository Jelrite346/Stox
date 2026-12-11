"""Deciders choose what to do. Both return a Decision; neither can bypass risk.py."""
from __future__ import annotations

import json
from typing import Protocol

from ..providers import make_openai_client, to_openai_tool
from .limits import Limits
from .models import Decision, Snapshot


class Decider(Protocol):
    def decide(self, snaps: dict[str, Snapshot], positions: list[dict], account: dict) -> Decision: ...


class RuleDecider:
    """Simple momentum baseline. Useful for judging whether the LLM adds anything."""

    def decide(self, snaps, positions, account) -> Decision:
        for sym, s in snaps.items():
            if not s.contracts or s.vwap is None or s.rsi14 is None or s.day_change_pct is None:
                continue
            if s.spot > s.vwap and s.rsi14 > 55 and s.day_change_pct > 0.2:
                kind, ok = "call", [c for c in s.contracts if c.kind == "call" and c.strike >= s.spot]
                structure = "long_call"
            elif s.spot < s.vwap and s.rsi14 < 45 and s.day_change_pct < -0.2:
                kind, ok = "put", [c for c in s.contracts if c.kind == "put" and c.strike <= s.spot]
                structure = "long_put"
            else:
                continue
            if ok:
                best = min(ok, key=lambda c: abs(c.strike - s.spot))
                return Decision("open", f"momentum {kind}", sym, structure, best.strike)
        return Decision("none", "no momentum signal")


SYSTEM = """You are an intraday options trader for a very small paper account. You trade only the symbols and
structures allowed below, using only the contracts listed in the data you are given.
A separate risk layer will reject anything that breaks limits, so do not try to work around them.
Doing nothing is a good answer. Only open a trade when the data supports a clear short-term edge, and
account for the bid-ask spread: you pay the ask and exit at the bid, so cheap, wide contracts lose money on entry.
For a debit spread, the long strike is the one you buy and the short strike is further out of the money.
Use only strikes that appear in the contract lists. Keep the reason to one or two sentences."""

DECIDE_TOOL = {
    "name": "decide",
    "description": "Submit exactly one decision for this cycle.",
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["none", "open", "close"]},
            "symbol": {"type": "string"},
            "structure": {"type": "string", "enum": ["long_call", "long_put", "call_debit_spread", "put_debit_spread"]},
            "long_strike": {"type": "number"},
            "short_strike": {"type": "number", "description": "Debit spreads only"},
            "position_id": {"type": "string", "description": "For close"},
            "reason": {"type": "string"},
        },
        "required": ["action", "reason"],
    },
}


class LLMDecider:
    def __init__(self, limits: Limits, model: str = "claude-sonnet-4-5"):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model, self.limits = model, limits

    def decide(self, snaps, positions, account) -> Decision:
        payload = {
            "allowed_symbols": list(self.limits.symbols),
            "allowed_structures": list(self.limits.structures),
            "max_loss_per_trade_usd": self.limits.max_loss_per_trade,
            "contract_multiplier": 100,
            "account": account,
            "open_positions": positions,
            "market": [s.for_llm() for s in snaps.values()],
        }
        resp = self.client.messages.create(
            model=self.model,
            max_tokens=600,
            system=SYSTEM,
            tools=[DECIDE_TOOL],
            tool_choice={"type": "tool", "name": "decide"},
            messages=[{"role": "user", "content": json.dumps(payload)}],
        )
        block = next((b for b in resp.content if b.type == "tool_use"), None)
        if block is None:
            return Decision("none", "model returned no decision")
        return _to_decision(block.input)


def _to_decision(a: dict) -> Decision:
    return Decision(
        action=a.get("action", "none"), reason=a.get("reason", ""), symbol=a.get("symbol"),
        structure=a.get("structure"), long_strike=a.get("long_strike"),
        short_strike=a.get("short_strike"), position_id=a.get("position_id"),
    )


class OpenAICompatDecider:
    """Works with Groq and any other OpenAI-compatible endpoint."""

    def __init__(self, limits: Limits, provider: str, model: str):
        self.client = make_openai_client(provider)
        self.model, self.limits = model, limits

    def decide(self, snaps, positions, account) -> Decision:
        payload = {
            "allowed_symbols": list(self.limits.symbols),
            "allowed_structures": list(self.limits.structures),
            "max_loss_per_trade_usd": self.limits.max_loss_per_trade,
            "contract_multiplier": 100,
            "account": account,
            "open_positions": positions,
            "market": [s.for_llm() for s in snaps.values()],
        }
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=600,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": json.dumps(payload)}],
            tools=[to_openai_tool(DECIDE_TOOL)],
            tool_choice={"type": "function", "function": {"name": "decide"}},
        )
        calls = resp.choices[0].message.tool_calls
        if not calls:
            return Decision("none", "model returned no decision")
        try:
            args = json.loads(calls[0].function.arguments)
        except json.JSONDecodeError:
            return Decision("none", "model returned malformed decision")
        return _to_decision(args)
