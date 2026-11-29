"""Read completed pool blocks from a registered multi-arm study."""

import json
from pathlib import Path

from .sim import SEATS


class StudyProgress:
    def __init__(self, folder: Path):
        self.folder = folder
        try:
            plan = json.loads((folder / "design.json").read_text(encoding="utf-8"))
            arms, groups = plan["arms"], plan["groups"]
            if (not isinstance(arms, list) or not arms or any(not isinstance(name, str) or not name for name in arms)
                    or len(set(arms)) != len(arms) or not isinstance(groups, dict) or not groups):
                raise ValueError("Expected distinct study arms and registered groups")
            self.groups = {}
            for name, panel in groups.items():
                seed, count = panel["seed"], panel["pairs"]
                if (not name or name in (".", "..") or "/" in name or "\\" in name or ":" in name
                        or type(seed) is not int or type(count) is not int or count < 1):
                    raise ValueError("Invalid registered study group")
                self.groups[name] = range(seed, seed + count)
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Could not read a registered study from {folder}: {error}") from error
        self.arms = arms
        self.blocks = {}
        self.saved = set()

    def _load_block(self, path):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            wins = []
            for arm in self.arms:
                pair = data[arm]
                if not isinstance(pair, list) or len(pair) != 2 or {game["actor"] for game in pair} != set(SEATS):
                    return None
                wins.append(sum(game["actor"] == game["winner"] for game in pair))
            return wins
        except (OSError, KeyError, TypeError, ValueError):
            return None

    def rows(self):
        lines = []
        for group, seeds in self.groups.items():
            folder = self.folder / group
            records = self.blocks.setdefault(group, {})
            if len(records) < len(seeds):
                for path in (folder / "batches").glob("*.json"):
                    if not path.stem.isdecimal():
                        continue
                    key = int(path.stem)
                    if key not in seeds or key in records:
                        continue
                    wins = self._load_block(path)
                    if wins is not None:
                        records[key] = wins
            games_per_arm = 2 * len(records)
            total = games_per_arm * len(self.arms)
            expected = 2 * len(seeds) * len(self.arms)
            if group not in self.saved and len(records) == len(seeds):
                try:
                    report = json.loads((folder / "matches.json").read_text(encoding="utf-8"))
                    if set(report["pools"]) == set(map(str, seeds)) and set(report["records"]) == set(self.arms):
                        self.saved.add(group)
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            status = "Results saved" if group in self.saved else "Partial results" if records else "Awaiting batches"
            cells = tuple(f"{sum(row[i] for row in records.values())}/{games_per_arm}"
                          if games_per_arm else "—" for i in range(len(self.arms)))
            lines.append((group, f"{total}/{expected}", status, *cells))
        return tuple(lines)
