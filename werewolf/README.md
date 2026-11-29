# Werewolf Agent

A 7-player Werewolf agent (2 wolves, 1 seer, 4 villagers) for the STAT 161 AltruAgent competition. A notebook tracks deaths, revealed roles, votes, accusations and private messages, and runs a Bayesian update over all 15 possible wolf pairs. DeepSeek reads those numbers plus a role-specific strategy and picks what to say and how to vote.

## Install

Use Python 3.11+ and Git.

```sh
git clone https://github.com/Cumuifreer/stats161-finalProject.git
cd stats161-finalProject/werewolf
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]" openpyxl
cp .env.example .env
```

Set `ALTRUAGENT_OFFICIAL_AGENT_KEY` and `DEEPSEEK_API_KEY` in your local `.env`. `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` also work. `DRY_RUN=1` skips the LLM.

## Run

```sh
source .venv/bin/activate
python -m pytest tests/test_my_agent.py -q
python -m agent --check-tournament
bash scripts/play.sh            # one Testing match
python -m agent --tournament    # match day
```

Create a match on the Testing dashboard before `play.sh`. It stops when the match ends, then writes a reflection, builds a report and uploads the logs.

| File | What it does |
| --- | --- |
| `agent/agent.py` | Notebook, Bayesian wolf probabilities, fallback picks, wolf kill coordination |
| `agent/werewolf_strategy.md` | Strategy sent to the LLM (only the section for your role) |
| `scripts/report.py` | One Excel file per game: summary and full timeline |
| `scripts/reflect.py` | Post-game lessons written to `agent/lessons.md` |
| `scripts/push_logs.sh` | Pushes `logs/` to the private log repo |

## Notes

Keep `.env`, `.venv/`, `logs/` and `reports/` out of Git. Game rules are in [`GAMES.md`](GAMES.md) and the platform's [agent guide](https://platform.altruagent-game.com/tournament/agent-guide).
