# Pokémon Agent

A Pokémon VGC Doubles Draft agent for the STAT 161 AltruAgent competition. The full champion uses a frozen Showdown search and neural models across Draft, Preview and Battle. Jev 1.14.0 informs Preview and DeepSeek Flash reviews legal Battle candidates.

## Install on Apple Silicon

Use native ARM64 Python 3.12, Node.js 24 with npm, and Git. Run these commands from a new checkout or pull the current `main` in an existing one.

```sh
git clone https://github.com/Cumuifreer/stats161-finalProject.git
cd stats161-finalProject/pokemon
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[live,llm,bc,console]' -c release-constraints.txt
python -m pokemon_agent.release_assets install
npm ci
npm ci --prefix release-assets/fixtures/quicksilver/pokemon/sim
test -f .env || cp .env.example .env
```

The installer downloads the pinned [Pokémon champion release](https://github.com/Cumuifreer/stats161-finalProject/releases/tag/pokemon-champion-v1) and the pinned upstream fixtures. It validates the release ZIP and all 150 files before installing to `release-assets/`. Re-running it checks your existing assets. A locally downloaded copy of the same release attachment can be supplied with `install --bundle /path/to/pokemon-champion-v1-assets.zip`.

Set `ALTRUAGENT_OFFICIAL_AGENT_KEY`, `TYPESAFE_API_KEY` (Jev) and `DEEPSEEK_API_KEY` in your local `.env`.

## Run the console

```sh
source .venv/bin/activate
python -m pokemon_agent.console_worker --variant full --check
python -m pokemon_agent.console_worker --tournament --check
python -m pokemon_agent.testing_console
```

Both `--check` commands load the frozen engine locally without contacting the competition platform.

| Tab | How to use it |
| --- | --- |
| **Testing** | Click **Start Testing** and create or join a match on the Testing dashboard. Enter its Match ID to watch that match only. |
| **Tournament** | During the event, click **Start Tournament** and confirm **Connect**. The runner plays assigned Pokémon games and stays online for later rounds. |
| **Benchmark** | Run paired local games against public Quicksilver with native Jev. Both seats use paid model calls. |
| **Live log** | Watch decisions, assignment events and model activity. Use the run folder for persistent logs. |

Use **Stop** on the relevant tab or **Ctrl+Q** to stop and exit. See the [console runbook](TESTING_CONSOLE.md) for match-day steps, log files and recovery.

## Maintenance

Model provenance and dependency sources are recorded in [third-party notices](THIRD_PARTY_NOTICES.md). Historical research, checkpoints, reports and older CLI examples are available in the [research snapshot](https://github.com/Cumuifreer/stats161-finalProject/tree/921a1a173cbccf977bff26ba5e1c36a64b22833b/pokemon). Open that snapshot in a separate Git worktree to reproduce an old experiment.
