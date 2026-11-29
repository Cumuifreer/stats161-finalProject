# Pokémon maintenance guide

This guide applies to `pokemon/`. Read [README.md](README.md) for installation and [TESTING_CONSOLE.md](TESTING_CONSOLE.md) for match operation. Keep changes scoped to this directory in the shared repository.

- Preserve the 21 frozen project assets in `assets/champion/`, the provider versions and the verified decision path. Use `release-assets.lock.json` to verify installed runtime assets. Keep historical experiments accessible through the research snapshot in the README.
- Reuse the pinned AltruAgent Starter for authentication and assignments. Keep Showdown and live play aligned on player-visible state and legal joint actions in `pokemon_agent/game.py`. Follow the supplied course rules for the event and the [official Pokémon API](https://api.altruagent-game.com/skill/pokemon) for protocol details.
- Testing and Tournament both use the full champion. Confirm real LLM participation when validating the decision path. Start or connect to a formal Tournament only when the user explicitly requests it.
- Keep API keys local in `.env`. Keep environments, the assembled `release-assets/` directory, generated research results, game captures and recovery state out of Git. Check the staged files for credentials before any authorized commit or push.
- For release changes, verify the asset hashes, run Testing and Tournament local preflight and exercise TUI start/stop. For protocol or simulator changes, run the relevant tests and run `replay` and `parity` on `tests/fixtures/testing-opening/*.jsonl`. This fixture contains anonymized Draft, Preview and opening Battle decisions from both seats of one Testing match.
- Avoid force-push or history rewrites. Commit, push or publish assets only with explicit authorization for that step.
