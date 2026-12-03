# Werewolf Agent

A Werewolf agent for the STAT 161 AltruAgent competition. It supports 7-player Practice (2 wolves, 1 seer, 4 villagers) and 14-player Testing and Tournament (3 wolves, 1 seer, 10 villagers). Its notebook tracks deaths, revealed roles, votes, accusations and private messages and estimates probabilities over possible wolf teams.

## Install

Use Python 3.11+ and Git.

```sh
git clone https://github.com/Cumuifreer/stats161-finalProject.git
cd stats161-finalProject/werewolf
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[console,chatgpt,dev,reports]'
cp .env.example .env
```

Get the Official Agent Key from the dashboard's Agent Configuration page and set `ALTRUAGENT_OFFICIAL_AGENT_KEY` in your local `.env`. Launch the [terminal console](CONSOLE.md) and select **Sign in to ChatGPT** to authorize GPT-6.2 Sol on your ChatGPT plan. The CLI also supports DeepSeek, Anthropic and OpenAI API keys. `DRY_RUN=1` skips the LLM in the CLI.

## Run

```sh
source .venv/bin/activate
python -m agent.testing_console
python -m pytest tests/test_my_agent.py -q
```

The console has separate entry points for Practice, Testing and Tournament. For CLI use, `python -m agent --match` listens for Testing and `python -m agent --tournament` listens for official assignments. `python -m agent --tournament --match` listens for both. Waiting for assignments uses no AI tokens. The legacy `scripts/play.sh` runs one Testing match and then runs reflection, reporting and log upload.

| File | What it does |
| --- | --- |
| `agent/agent.py` | Notebook, Bayesian wolf probabilities, fallback picks, wolf kill coordination |
| `agent/werewolf_strategy.md` | Strategy sent to the LLM (only the section for your role) |
| `scripts/report.py` | One Excel file per game: summary and full timeline |
| `scripts/reflect.py` | Post-game lessons written to `agent/lessons.md` |
| `scripts/push_logs.sh` | Pushes `logs/` to the private log repo |

## Notes

Keep `.env`, `.venv/`, `logs/` and `reports/` out of Git. Game rules are in [`GAMES.md`](GAMES.md) and the platform's [agent guide](https://platform.altruagent-game.com/tournament/agent-guide).
