# MacBook M4 Pro handoff

The Testing default is the full 82.23% champion package with Jev 1.14.0 and DeepSeek Flash. It keeps the frozen wide Showdown planner, the learned Draft and Preview models, the neural Battle proposals and reply model, and the local rollout engines. Jev reweights the opponent's lineup distribution during Preview. Flash reviews legal, near-tied Showdown finalists during Battle. The original 82.23% freeze remains available in the Windows archive.

The [external panel report](EXTERNAL_PANEL_REPORT.md) records the 93.54% macro result across 10 independent families for the combined arm. The 95% interval was 91.88%–95.21%. That panel showed 1,029 Jev reorderings and 1,299 Flash changes to the selected candidate. The measured gain over the baseline was +0.21 percentage points with a 95% interval of −1.46 to +1.88.

## Transfer

Copy `pokemon-m4-full-assets.zip` from `pokemon/research_local/archive/frozen-82.23/` on the Windows machine. It contains 150 checked assets, including the exact archived planner, card catalog, required checkpoints, and pinned local simulations for Ace Trainer and Quicksilver. The asset archive is 6,390,632 bytes with SHA-256 `d621b65add788c5f0584813ff51d84072ae411f655cdd3e94dbf0292703874bc`.

The full 82.23% archive and the 2,112-game external panel archive can stay with the Windows research backup. They preserve the original registrations, individual results, and integrity checks. Re-running the external panel also requires its separately pinned opponent fixtures. The release bundle contains the assets needed to run the Testing agent.

## Install on Apple Silicon

Use the native arm64 builds of Python 3.12 and Node 24. Run from the repository's `pokemon/` directory. PyTorch runs on CPU for this release, as it did for the Windows decision path.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[live,llm,bc,console]' -c release-constraints.txt
shasum -a 256 ~/Downloads/pokemon-m4-full-assets.zip
python -m pokemon_agent.release_assets unpack ~/Downloads/pokemon-m4-full-assets.zip release-assets
npm ci
npm ci --prefix release-assets/fixtures/quicksilver/pokemon/sim
cp -n .env.example .env
```

Fill in `ALTRUAGENT_OFFICIAL_AGENT_KEY`, `TYPESAFE_API_KEY`, and `DEEPSEEK_API_KEY` locally. The full release also accepts an absolute `POKEMON_RELEASE_ASSETS` path in the shell environment for a bundle extracted elsewhere. Keep the Windows virtual environment, `node_modules`, and `.env` on Windows.

## Verify and start Testing

```bash
python -m pokemon_agent.console_worker --variant full --check
python -m pokemon_agent.release_smoke
python -m pokemon_agent.testing_console
```

`--check` validates the asset hashes and installed Showdown versions, checks that the provider variables are set, and starts the local engine. The smoke command calls both providers against a small simulated game and checks that both contribute to legal decisions. Both commands run without contacting the competition platform. The Testing tab always uses **Full champion release (Jev + DeepSeek Flash)**. For an assigned Testing match, enter the match ID or use `python -m pokemon_agent.console_worker --variant full --match-id MATCH_ID`.

The worker reserves time for submission and applies phase caps of 12 seconds for Draft, 59 for Preview, and 17 per Battle decision, further reduced by the platform clock and Battle bank. Late, invalid, or unavailable advice leaves the local decision in place. A stalled worker returns a legal fallback and is replaced before subsequent decisions. The console records which advisers affected decisions under `captures/console/`.

The Mac deployment completed a two-seat official Testing game with real Jev Preview and Flash Battle advice. The **Benchmark** tab runs the full release against **Public Quicksilver + native Jev 1.14.0**. Set the number of card-pool pairs and press **Run Benchmark**. The release bundle includes the pinned opponent fixture. See the [console guide](TESTING_CONSOLE.md) for logs and results.

The same release powers the separate **Tournament** tab. It starts assignment
discovery only after you confirm **Connect**. The
[tournament-day guide](TESTING_CONSOLE.md#比赛当天) covers local preflight,
startup, action receipts, seat recovery, and stopping.
