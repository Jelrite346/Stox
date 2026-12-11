"""LLM agent loop using Anthropic tool calling."""
from __future__ import annotations

from .tools import TOOL_SPECS, Toolbox

SYSTEM = """You are a portfolio analyst assistant. Use the tools to get real numbers; never invent prices or figures.
You cannot place trades. Present any rebalance as a proposal for the user to review and execute themselves.
Mention tax consequences and that this is not financial advice when you propose trades. Be concise."""

MAX_STEPS = 8


class PortfolioAgent:
    def __init__(self, toolbox: Toolbox, model: str = "claude-sonnet-4-5"):
        import anthropic

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model
        self.toolbox = toolbox
        self.messages: list[dict] = []

    def ask(self, question: str) -> str:
        self.messages.append({"role": "user", "content": question})
        for _ in range(MAX_STEPS):
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                system=SYSTEM,
                tools=TOOL_SPECS,
                messages=self.messages,
            )
            self.messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason != "tool_use":
                return "".join(b.text for b in resp.content if b.type == "text")
            results = [
                {
                    "type": "tool_result",
                    "tool_use_id": b.id,
                    "content": self.toolbox.call(b.name, b.input),
                }
                for b in resp.content
                if b.type == "tool_use"
            ]
            self.messages.append({"role": "user", "content": results})
        return "Stopped: too many tool steps without a final answer."
