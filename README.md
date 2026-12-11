# portfolio-agent

## Portfolio analyst (read-only)
`python -m portfolio_agent report | rebalance | chat`

## LLM provider
Default is Groq (free tier). Get a key at https://console.groq.com and set it:
```
export GROQ_API_KEY="gsk_..."          # Windows PowerShell: $env:GROQ_API_KEY="gsk_..."
```
Use `--provider anthropic` (needs `ANTHROPIC_API_KEY`) or `--model <id>` to switch. Default Groq model: `openai/gpt-oss-120b`.
Never commit keys. `--decider rules` needs no key.

## Options paper trader (AMD, SPY)
```
python -m portfolio_agent.trader once   --decider rules      # one cycle, no API key needed
python -m portfolio_agent.trader run    --decider llm        # loop every 5 min (needs GROQ_API_KEY)
python -m portfolio_agent.trader status                      # P&L and open positions
```
- Paper only. `RobinhoodBroker` is a stub that refuses to run.
- Limits live in `trader/limits.py` and are enforced by `trader/risk.py`, not by the model.
- Every cycle is appended to `decisions.jsonl`. Account state is in `paper_state.json`.
- `--decider rules` is a momentum baseline to compare the LLM against.
- `--ignore-hours` is for testing outside market hours only.
- Data is delayed Yahoo data, so paper fills are optimistic compared with live trading.
