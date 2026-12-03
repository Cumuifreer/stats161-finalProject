# Pokémon Agent

A Pokémon VGC Doubles Draft agent for the STAT 161 AltruAgent competition. The full champion uses a frozen Showdown search and neural models across Draft, Preview and Battle. Jev 1.14.0 informs Preview. The console defaults to gpt-6.2-sol with medium reasoning for Battle review.

## Install on Apple Silicon

Use native ARM64 Python 3.12, Node.js 24 with npm, and Git. Run these commands from a new checkout or pull the current `main` in an existing one.

```sh
git clone https://github.com/Cumuifreer/stats161-finalProject.git
cd stats161-finalProject/pokemon
./setup-mac.sh
```

After a pull, run `./setup-mac.sh` again from `pokemon/`. Setup prepares the Python and Node dependencies, assembles the runtime from the champion files in Git and the pinned upstream fixtures, and checks all 150 file hashes. It also creates `.env` from the template if needed. First-time setup needs network access for dependencies.

Set `ALTRUAGENT_OFFICIAL_AGENT_KEY` and `TYPESAFE_API_KEY` (Jev) in your local `.env`. Authorize ChatGPT once with `.venv/bin/python -m pokemon_agent.chatgpt_oauth login`. If you select DeepSeek Flash, set `DEEPSEEK_API_KEY` in `.env`.

## Run the console

```sh
source .venv/bin/activate
python -m pokemon_agent.console_worker --variant gpt --check
python -m pokemon_agent.console_worker --tournament --chatgpt --check
python -m pokemon_agent.testing_console
```

Both `--check` commands load the frozen engine locally without contacting the competition platform.

| Tab | How to use it |
| --- | --- |
| **Testing** | Click **Start Testing** and create or join a match on the Testing dashboard. Enter its Match ID to watch that match only. |
| **Tournament** | During the event, click **Start Tournament** and confirm **Connect**. The runner plays assigned Pokémon games and stays online for later rounds. |
| **Benchmark** | Run paired local games against public Quicksilver with native Jev. Both seats use paid model calls. |
| **Live log** | Watch decisions, assignment events and model activity. Use the run folder for persistent logs. |

Use **Battle adviser** in any of the three run tabs to choose DeepSeek Flash or ChatGPT OAuth. Use **Stop** on the relevant tab or **Ctrl+Q** to stop and exit. See the [console runbook](TESTING_CONSOLE.md) for sign-in, match-day steps, log files and recovery.

## Maintenance

Model provenance and dependency sources are recorded in [third-party notices](THIRD_PARTY_NOTICES.md). Historical research, checkpoints, reports and older CLI examples are available in the [research snapshot](https://github.com/Cumuifreer/stats161-finalProject/tree/921a1a173cbccf977bff26ba5e1c36a64b22833b/pokemon). Open that snapshot in a separate Git worktree to reproduce an old experiment.
