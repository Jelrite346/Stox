from __future__ import annotations

import argparse
import sys

from . import analytics
from .market import YahooMarketData
from .providers import PROVIDERS, default_model
from .portfolio import load_holdings
from .tools import Toolbox


def report(toolbox: Toolbox) -> None:
    pos = toolbox._pos()
    view = pos[["ticker", "shares", "price", "value", "gain_pct", "weight", "target_weight"]]
    print(view.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print(f"\nTotal value: ${pos['value'].sum():,.2f}   Total gain: ${pos['gain'].sum():,.2f}")
    m = analytics.risk_metrics(toolbox.holdings, toolbox.market.history(toolbox.tickers, 252))
    print(
        f"1y return {m['period_return']:.1%} | vol {m['annualized_volatility']:.1%} | "
        f"max drawdown {m['max_drawdown']:.1%}"
    )
    for f in analytics.flags(pos):
        print("FLAG:", f)


def rebalance(toolbox: Toolbox) -> None:
    plan = analytics.rebalance_plan(toolbox._pos())
    if not plan:
        print("No trades needed.")
    for t in plan:
        print(f"{t['action']:4} {t['shares']:>5} {t['ticker']:6} ~${t['approx_value']:,.2f} {t['note']}")
    print("\nProposal only. Nothing was executed. Not financial advice.")


def chat(toolbox: Toolbox, provider: str, model: str) -> None:
    from .agent import OpenAICompatAgent, PortfolioAgent

    agent = PortfolioAgent(toolbox, model) if provider == "anthropic" else OpenAICompatAgent(toolbox, provider, model)
    print("Ask about your portfolio (empty line to quit).")
    while (q := input("> ").strip()):
        print(agent.ask(q), "\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="portfolio-agent")
    ap.add_argument("command", choices=["report", "rebalance", "chat"])
    ap.add_argument("--holdings", default="holdings.csv")
    ap.add_argument("--provider", choices=list(PROVIDERS), default="groq")
    ap.add_argument("--model", default=None, help="defaults to the provider's default model")
    args = ap.parse_args(argv)
    try:
        toolbox = Toolbox(load_holdings(args.holdings), YahooMarketData())
        {"report": report, "rebalance": rebalance}.get(args.command, lambda t: chat(t, args.provider, args.model or default_model(args.provider)))(toolbox)
    except (ValueError, RuntimeError, OSError, ImportError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
