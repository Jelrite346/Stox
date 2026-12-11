from __future__ import annotations

import argparse
import sys
import time as _time
from dataclasses import replace

from .broker import PaperBroker
from .data import YahooData
from ..providers import PROVIDERS, default_model
from .decider import LLMDecider, OpenAICompatDecider, RuleDecider
from .limits import Limits
from .runner import ET, Trader, market_open
from datetime import datetime


def status(broker: PaperBroker) -> None:
    s = broker.state
    closed = broker.closed()
    pnl = sum(c["pnl"] for c in closed)
    wins = sum(1 for c in closed if c["pnl"] > 0)
    print(f"Start ${s['start']:.2f} | cash ${s['cash']:.2f} | open {len(s['positions'])} | closed {len(closed)}")
    if closed:
        print(f"Realized P&L ${pnl:.2f} | win rate {wins / len(closed):.0%}")
    for p in s["positions"]:
        print("OPEN  ", p["id"], p["symbol"], p["structure"], f"debit {p['entry_debit']:.2f}", p["expiry"])
    for c in closed[-10:]:
        print("CLOSED", c["id"], c["symbol"], c["structure"], f"pnl ${c['pnl']:.2f}", c["exit_reason"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="portfolio_agent.trader")
    ap.add_argument("command", choices=["once", "run", "status"])
    ap.add_argument("--bankroll", type=float, default=50.0)
    ap.add_argument("--state", default="paper_state.json")
    ap.add_argument("--log", default="decisions.jsonl")
    ap.add_argument("--decider", choices=["llm", "rules"], default="llm")
    ap.add_argument("--provider", choices=list(PROVIDERS), default="groq")
    ap.add_argument("--model", default=None, help="defaults to the provider's default model")
    ap.add_argument("--interval", type=int, default=300, help="seconds between cycles")
    ap.add_argument("--ignore-hours", action="store_true", help="test only: skip market-hours and staleness checks")
    args = ap.parse_args(argv)

    limits = Limits(bankroll=args.bankroll)
    broker = PaperBroker(args.state, args.bankroll)
    if args.command == "status":
        status(broker)
        return 0
    try:
        model = args.model or default_model(args.provider)
        if args.decider == "rules":
            decider = RuleDecider()
        elif args.provider == "anthropic":
            decider = LLMDecider(limits, model)
        else:
            decider = OpenAICompatDecider(limits, args.provider, model)
    except Exception as e:
        print(f"Could not start LLM decider ({e}). Set the provider's API key (GROQ_API_KEY or ANTHROPIC_API_KEY) or use --decider rules.", file=sys.stderr)
        return 1
    trader = Trader(broker, YahooData(), decider, limits, args.log, check_hours=not args.ignore_hours)
    if args.command == "once":
        rec = trader.cycle()
        print(rec.get("status"), *rec["events"], sep="\n")
        if rec.get("decision"):
            print("decision:", rec["decision"])
        return 0
    print("Paper trading. Ctrl-C to stop. Positions are force-closed at", limits.force_close)
    try:
        while True:
            rec = trader.cycle()
            print(datetime.now(ET).strftime("%H:%M"), rec.get("status"), *rec["events"], sep=" | ")
            _time.sleep(args.interval)
    except KeyboardInterrupt:
        status(broker)
    return 0


if __name__ == "__main__":
    sys.exit(main())
