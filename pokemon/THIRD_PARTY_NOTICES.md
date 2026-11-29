# Pokémon release sources

The approved `pokemon-champion-v1-assets.zip` release contains 21 project files. These are the original frozen checkpoint weights and configuration, the frozen planner and the historical card catalog. The ZIP SHA-256 is pinned in the installer. The project and upstream file SHA-256 values are in [release-assets.lock.json](release-assets.lock.json).

| Component | Pinned source and terms |
| --- | --- |
| Ace Trainer | The installer fetches required files from [`b74574abb0c5cb26f3107a4d0a389c0dc25c2a52`](https://github.com/holmjames/ace-trainer-claude/tree/b74574abb0c5cb26f3107a4d0a389c0dc25c2a52). A license file was not found in that snapshot. |
| Quicksilver | The installer fetches required files from [`198ee85c350ef06e0239afe8ae83563f3035da43`](https://github.com/abubakarsiddik31/quicksilver-hok/tree/198ee85c350ef06e0239afe8ae83563f3035da43), which includes the [upstream MIT license](https://github.com/abubakarsiddik31/quicksilver-hok/blob/198ee85c350ef06e0239afe8ae83563f3035da43/LICENSE). The installer verifies the exact frozen bytes, including the line endings of the Windows fixture. |
| AltruAgent Starter | pip fetches [`d94be8c8d0a9cbbcf3a4cefadcde4da69d079bc9`](https://github.com/UCLA-Trustworthy-AI-Lab/altruagent-starter/tree/d94be8c8d0a9cbbcf3a4cefadcde4da69d079bc9) as specified in [pyproject.toml](pyproject.toml). A license file was not found in that snapshot. |
| Pokémon Showdown and `@pkmn/sim` | npm installs Pokémon Showdown 0.11.11 and `@pkmn/sim` 0.10.11 from their respective lockfiles. Both packages declare MIT. |

Python dependencies for the validated Apple Silicon runtime are pinned in [release-constraints.txt](release-constraints.txt). The owned project pack and dependency provenance can be verified without starting a match.
