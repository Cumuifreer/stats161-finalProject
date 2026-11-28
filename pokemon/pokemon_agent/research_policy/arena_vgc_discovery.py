"""Discover active VGC Arena entrants from rendered public standings metadata."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.request import Request, urlopen

from ..draft_league import read, save


ARENA = "https://pkmn.ai/arena/ladders/vgc/"
LIMIT = 900_000
PROJECT = re.compile(r"/projects/([a-z0-9-]+)/")
REPO = re.compile(r"https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/?")


class Standings(HTMLParser):
    def __init__(self):
        super().__init__()
        self.inside = False
        self.rows = []
        self.row = None
        self.cell = None
        self.reading = None

    def handle_starttag(self, tag, values):
        attrs = dict(values)
        if tag == "table":
            self.inside = "standings-table" in attrs.get("class", "").split()
        elif not self.inside:
            return
        elif tag == "tr" and attrs.get("data-active") == "true":
            self.row = {"cells": [], "name": "", "version": "", "provisional": "provisional" in attrs.get("class", "").split()}
        elif self.row is None:
            return
        elif tag == "td":
            self.cell = []
        elif tag == "a":
            url = attrs.get("href", "")
            project, repo = PROJECT.fullmatch(url), REPO.fullmatch(url)
            if project:
                self.row["project"] = project[1]
                self.reading = "name"
            elif repo and attrs.get("title") == "Source":
                self.row["repository"] = repo[1]
        elif tag == "code" and self.row.get("project"):
            self.reading = "version"

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        if self.reading:
            self.row[self.reading] += data

    def handle_endtag(self, tag):
        if tag in ("a", "code"):
            self.reading = None
        elif tag == "td" and self.cell is not None:
            self.row["cells"].append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            cells = self.row.pop("cells")
            if len(cells) >= 5 and self.row.get("project") and self.row["name"].strip() and self.row["version"].strip():
                record = self.row | {"name": self.row["name"].strip(), "version": self.row["version"].strip(),
                                     "pair_results": cells[4]}
                self.rows.append(record)
            self.row = self.reading = None
        elif tag == "table":
            self.inside = False


def discover(payload, previous):
    if len(payload) > LIMIT:
        raise ValueError("The Arena snapshot is larger than expected")
    parser = Standings()
    parser.feed(payload.decode("utf-8"))
    parser.close()
    if not parser.rows:
        raise ValueError("No active Arena rows were parsed")
    versions = {}
    previously = {row["project"]: set(row["versions"]) for row in previous}
    for row in parser.rows:
        key = row["project"]
        record = versions.setdefault(key, {"project": key, "name": row["name"],
                     "url": f"https://pkmn.ai/projects/{key}/", "versions": [], "entries": [],
                     "integration_status": "source review required"})
        if row["version"] in record["versions"]:
            raise ValueError("Duplicate active Arena version")
        if repo := row.get("repository"):
            if record.get("repository", repo).lower() != repo.lower():
                raise ValueError("One arena project points to inconsistent repositories")
            record["repository"] = repo
        record["versions"].append(row["version"])
        record["entries"].append({name: row[name] for name in ("version", "provisional", "pair_results")})
    for key, row in versions.items():
        if not row.get("repository"):
            row["integration_status"] = "no source repository linked in standings"
        row["change"] = ("newly_seen" if key not in previously else "versions_changed"
                         if set(row["versions"]) != previously[key] else "seen")
    return list(versions.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new Arena discovery report")
    if args.snapshot:
        if args.snapshot.stat().st_size > LIMIT:
            parser.error("The local snapshot is too large")
        payload = args.snapshot.read_bytes()
    else:
        with urlopen(Request(ARENA, headers={"User-Agent": "pokemon-opponent-discovery"}), timeout=12) as response:
            if response.url != ARENA:
                raise ValueError("An unexpected URL provided the Arena standings")
            payload = response.read(LIMIT + 1)
    previous = read(args.previous)["projects"] if args.previous else []
    projects = discover(payload, previous)
    save(args.output, {"source": ARENA, "snapshot_sha256": sha256(payload).hexdigest(),
        "observed_at_utc": datetime.now(timezone.utc).isoformat(), "source_scope": "external Reg M-C VGC standings",
        "projects": projects, "project_count": len(projects), "rows": sum(len(row["versions"]) for row in projects),
        "new_integrations": 0, "api_attempts": 0})
    print([(row["project"], row["versions"]) for row in projects])


if __name__ == "__main__":
    main()
