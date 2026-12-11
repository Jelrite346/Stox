"""LLM provider settings. Groq (and other OpenAI-compatible hosts) use the openai package."""
from __future__ import annotations

import os

PROVIDERS = {
    "groq": {"base_url": "https://api.groq.com/openai/v1", "env": "GROQ_API_KEY", "model": "openai/gpt-oss-120b"},
    "anthropic": {"base_url": None, "env": "ANTHROPIC_API_KEY", "model": "claude-sonnet-4-5"},
}


def default_model(provider: str) -> str:
    return PROVIDERS[provider]["model"]


def make_openai_client(provider: str):
    cfg = PROVIDERS[provider]
    key = os.environ.get(cfg["env"])
    if not key:
        raise RuntimeError(f"{cfg['env']} is not set")
    from openai import OpenAI

    return OpenAI(api_key=key, base_url=cfg["base_url"])


def to_openai_tool(spec: dict) -> dict:
    return {"type": "function", "function": {
        "name": spec["name"], "description": spec["description"], "parameters": spec["input_schema"]}}
