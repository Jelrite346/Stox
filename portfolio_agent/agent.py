"""LLM agent loop using Anthropic tool calling."""
from __future__ import annotations

import json

from .providers import make_openai_client, to_openai_tool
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


class OpenAICompatAgent:
    """Same loop as PortfolioAgent, for Groq and other OpenAI-compatible hosts."""

    def __init__(self, toolbox: Toolbox, provider: str, model: str):
        self.client = make_openai_client(provider)
        self.model, self.toolbox = model, toolbox
        self.messages: list[dict] = [{"role": "system", "content": SYSTEM}]
        self.tools = [to_openai_tool(t) for t in TOOL_SPECS]

    def ask(self, question: str) -> str:
        self.messages.append({"role": "user", "content": question})
        for _ in range(MAX_STEPS):
            resp = self.client.chat.completions.create(
                model=self.model, max_tokens=1500, messages=self.messages, tools=self.tools)
            msg = resp.choices[0].message
            self.messages.append(msg.model_dump(exclude_none=True))
            if not msg.tool_calls:
                return msg.content or ""
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                self.messages.append({"role": "tool", "tool_call_id": tc.id,
                                      "content": self.toolbox.call(tc.function.name, args)})
        return "Stopped: too many tool steps without a final answer."
