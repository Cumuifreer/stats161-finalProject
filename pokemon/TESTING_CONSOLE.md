# Pokémon console runbook

Complete the [installation and environment setup](README.md#install-on-apple-silicon), then run `python -m pokemon_agent.testing_console` from the activated environment.

## Testing

Open **Testing** and click **Start Testing**. Create or join the game in the Testing dashboard. Enter a Match ID before starting if the runner should watch one specific game. The equivalent CLI command is `python -m pokemon_agent.console_worker --variant full --match-id MATCH_ID`.

The status area shows the active phase, decision source and elapsed time. Click **Stop** at the end to shut down the Testing runner.

## Tournament day

1. Check registration and Self Hosted setup on the official dashboard. Run `python -m pokemon_agent.console_worker --tournament --check` locally.
2. Stop any Testing or Tournament runner using the same Official Agent Key. Open the **Tournament** tab, click **Start Tournament**, then confirm **Connect**. The runner starts discovery only after confirmation.
3. Keep the Mac and runner online between rounds. The Starter discovers assigned Pokémon seats, renews the lease and waits for the next assignment after each game. Watch **Live log** for the assignment, connection deadline and result.
4. Click **Stop Tournament** after your last game or press **Ctrl+Q** to stop and exit. To reconnect, reopen the tab and confirm **Connect** again. The Starter can resume seats still assigned to you. Platform clocks continue while the local runner is stopped.

For a deliberately launched CLI session with persistent logs, run the following and stop it with **Ctrl+C**.

```sh
run_dir="$PWD/captures/console/tournament-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$run_dir"
POKEMON_CAPTURE_DIR="$run_dir/decisions" POKEMON_CONSOLE_USAGE_FILE="$run_dir/api-usage.jsonl" \
  python -m pokemon_agent.console_worker --tournament 2>&1 | tee "$run_dir/run.log"
```

`python -m pokemon_agent.release_smoke --tournament` runs a complete local Showdown game with real Jev and Flash requests in a simulated Tournament context. It does not contact the competition platform.

## Benchmark

The console pairs the full champion with public Quicksilver + native Jev 1.14.0. One card-pool pair runs two games with seats swapped. Leave the seed blank to draw a fresh one. Results include phase latency, timeouts, bank forfeits and model activity. The historical fingerprint index and local registrations prevent previously used pools from being reused. Both seats call paid APIs.

## Logs

The console displays each run directory under `captures/console/`.

| File | What it records |
| --- | --- |
| `run.log` | Assignment, match status, connection retries and runner output |
| `decisions/*.jsonl` | Legal action, source and local decision time |
| `decisions/receipts/*.jsonl` | Tournament submission verdict, version and elapsed time through the receipt |
| `api-usage.jsonl` | Provider calls, outcomes and returned usage |
| `results/` | Benchmark registration, paired games and summary |

Fallbacks appear as `clock_fallback`, `timeout_fallback` or `worker_error_fallback`. Tournament recovery state is stored in `captures/console/tournament-recovery/`, including an acknowledged Preview lineup and the remaining request budget. **Ctrl+L** clears the on-screen view. The files remain available.
