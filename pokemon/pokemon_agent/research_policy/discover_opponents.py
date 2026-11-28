"""Locate and deduplicate external policies and papers without loading code."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from shutil import which
import subprocess
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from xml.etree import ElementTree


QUERIES = (
    '"pokemon showdown" "vgc" "agent" in:readme archived:false fork:false',
    '"pokemon" "doubles" "battle ai" in:readme archived:false fork:false',
    '"pokemon vgc" "reinforcement learning" in:readme archived:false fork:false',
    '"pokemon showdown" "doubles" "offline RL" in:readme archived:false fork:false',
    '"pokemon showdown" "doubles" "expectimax" in:readme archived:false fork:false',
    '"pokemon showdown" "vgc" "jev" in:readme archived:false fork:false',
    '"pokemon showdown" "doubles" "rollout" "checkpoint" in:readme archived:false fork:false',
)


REVIEWED = {
    "sethkarten/pokechamp": ("PokéChamp", "Reg I v1.2 doubles source reviewed; custom license and offline adapter pending",
                             "f5c359e166625bc1d2955aeaf9c90188b1243550"),
    "atharva2099/hardread": ("Hardread", "released Qwen adapter trained for Gen 4 OU singles", None),
    "skyocrandive/pokemondoublebattlesia": ("Pokemon Double Battles IA", "Gen 8 Series 7 strategy; license unconfirmed", None),
    "akkshay0107/p0": ("p0", "MIT Reg M-C research source; no verified published policy checkpoint", None),
    "pkmnbotguy/pkmn_stuff": ("mewstruck", "MIT-0 research source; standalone checkpoint withheld",
                             "68b3874ad79b987bc384850550679d1c4e7e0216"),
    "dcabatin/ninjask": ("Ninjask", "MIT Reg M-C simulator; no competitive agent",
                        "8a59175f3915771285cd16fce5d7f788610ff242"),
    "joshuamatalon/champions-lab": ("Champions Lab", "reviewed Gen 9 course Preview and Battle calibration",
                                   "09d59984631dd2a45fb21700970c65ee24cf7d0f"),
    "boyd-christiansen/pkmn": ("pkmn", "public training pipeline; license and deployable opponent unconfirmed",
                               "1064608fa71903aba923156266ea3db3b7e17888"),
    "hsahovic/poke-env": ("poke-env", "local calibration", "bab3673909666f68814a239dfa2a957c1f5c07aa"),
    "cameronangliss/vgc-bench": ("VGC-Bench", "local calibration", "d79f9532947ac114dce1dda2456a590afcd375b2"),
    "philmantatsky/vgc-pokemon-showdown-ai": ("VGC-Bench", "missing primary weights", None),
    "temurascendancy/ece1508project": ("VGC-Bench", "DQN endgames with VGC-Bench data and encoder; license unconfirmed",
                                     "5419cee2adc83f32a891c693f0dd44ee47989ad7"),
    "ayman-codes/game-theoretic-rl-mlops-engine": (None, "competition-restricted license; playable policy unconfirmed",
                                                  "14fe604b894c92ac035ead1e382f6f0bbaf82ceb"),
    "kabir1607/rl_midsem_kabir_aarush": (None, "fixed-team singles variance study; license unconfirmed",
                                       "7d591bbcd6eb887e096679e4aabe812b7aa976cb"),
    "llhtoby38/champteams-sim": ("ChampTeams", "local calibration", "17af6f0fa7d5947e0ceead90412fd6fc1889997a"),
    "bhaveshthapar/rotomai": ("RotomAI", "local calibration", "3cdc430f815b51fdaa12f3dd619b94fb8028896c"),
    "caymansimpson/elitefurretai": ("EliteFurretAI", "MIT three-head model; author checkpoint not published",
                                  "ebee08a1dddfe41069ef70a288c27e49ff79c117"),
    "caymansimpson/reuniclusvgc": ("EliteFurretAI", "DQN predecessor; author moved development to EliteFurretAI",
                                "810848438709e1ed9c1665650128e02fb63170b5"),
    "bheau-projects/ezpe": ("EZPE", "course scorer calibration", "21ca1f03cae24400d255dbd875320ce1ae036ec9"),
    "abubakarsiddik31/quicksilver-hok": ("Quicksilver", "public course reference", None),
    "blueshadow0107/showdown-brain": ("Showdown Brain", "native doubles value-policy calibration",
                                      "a8b4e1a6828391150b1655b7f40da1ee98e93d46"),
    "davidemodolo/alphamon": ("AlphaMon", "course calibration with reconstructed vocabulary",
                              "df25d619417ee1f56f0b6d751b873f11d130c3a5"),
    "haggyroth/nidozo": ("Nidozo", "published doubles adviser calibrated locally; no LLM",
                         "37db7dbf36e223a4352743a9d40ac6b0d2a135a0"),
    "gary5876/vgc-ai": ("vgc-ai", "vgc2 engine-dependent; source reviewed",
                       "c130859be78cf8afafc70ad68814b7164028541d"),
    "willhoop/abra": ("ABRA", "published joint policy course calibration",
                     "cc54b902730bc4993c9965f607d1d37c7b74a665"),
    "fangzipei/let-jev-play-pokemon": ("Jev-Poke", "native L2 policy with authorized TypeSafe transport",
                                      "9dd680aac460fe37e2907432664f1534cf994e1a"),
    "nolelle/pokemon-vgc-ai": ("Nolelle VGC", "Reg M-C method review; license and named v3c checkpoint unconfirmed",
                              "476c1eb3b295d73843fec58bbeca7688367a3fd9"),
    "aaronzeng-cmu/pokemonchampbot": ("PokemonChampBot", "Reg M-C inference review; license and weights unconfirmed",
                                     "461e2a5f5aa16c8fa46e07576a4eebe8e3e43864"),
    "jdub323/vgc-master": ("vgc-master", "research reference; no confirmed redistribution license", None),
    "spedr/pikapro-engine": ("Pikapro", "Reg I training engine validated locally; no published mikumiku policy",
                              "0bfff72d3b6a15ce56a226655b8fce45a15d3016"),
    "ayman-codes/dongimon-vgc-ai-engine": ("Dongimon", "license unconfirmed", None),
    "phakeoa/victory-dance": ("Victory-Dance", "missing weights and confirmed license",
                             "016f59e15485fd9f1efb4ea1afee43fab1bf2b8b"),
}

PAPER_QUERY = '(ti:pokemon OR ti:pokémon) AND (abs:showdown OR abs:vgc OR abs:"video game championships")'
ATOM = "{http://www.w3.org/2005/Atom}"


def discover_papers(per_query, previous, *, get=None):
    params = urlencode({"search_query": PAPER_QUERY, "max_results": per_query,
                        "sortBy": "lastUpdatedDate", "sortOrder": "descending"})
    request = Request(f"https://export.arxiv.org/api/query?{params}", headers={
        "Accept": "application/atom+xml", "User-Agent": "pokemon-opponent-discovery",
    })
    try:
        # Use the system certificate chain on Windows, including intermediates
        # that the Python environment may not have cached.
        windows_curl = which("curl.exe") if get is None and os.name == "nt" else None
        if windows_curl:
            result = subprocess.run(
                [windows_curl, "--silent", "--show-error", "--fail", "--proto", "=https",
                 "--max-time", "15", "--max-filesize", "1048576", "--url", request.full_url],
                capture_output=True, check=True, timeout=16,
            )
            payload = result.stdout
        else:
            with (get or urlopen)(request, timeout=15) as response:
                payload = response.read(1024 * 1024 + 1)
        if len(payload) > 1024 * 1024 or b"<!DOCTYPE" in payload.upper():
            raise ValueError("Unexpected arXiv feed")
        feed = ElementTree.fromstring(payload)
    except (URLError, TimeoutError, ValueError, ElementTree.ParseError, subprocess.SubprocessError) as error:
        return {"query": PAPER_QUERY, "error": str(error)}, []
    prior = {row["id"]: row["version"] for row in previous}
    found = {}
    for entry in feed.findall(ATOM + "entry"):
        url = entry.findtext(ATOM + "id", "")
        key = re.fullmatch(r"https?://arxiv\.org/abs/(\d{4}\.\d{4,5})(v\d+)?", url)
        if key is None:
            continue
        identity, suffix = key.groups()
        version = int(suffix[1:]) if suffix is not None else 1
        if identity in found and found[identity]["version"] >= version:
            continue
        status = ("newly_seen" if identity not in prior else
                  "updated" if version > prior[identity] else "seen")
        found[identity] = {
            "id": identity, "version": version, "url": f"https://arxiv.org/abs/{identity}{suffix or ''}",
            "title": " ".join(entry.findtext(ATOM + "title", "").split()),
            "published": entry.findtext(ATOM + "published"), "updated": entry.findtext(ATOM + "updated"),
            "change_since_snapshot": status,
        }
    return {"query": PAPER_QUERY, "hits": len(found)}, list(found.values())


def annotate(projects, previous):
    seen = {row["repository"].lower(): row for row in previous}
    for row in projects:
        name = row["repository"].lower()
        earlier = seen.get(name)
        row["change_since_snapshot"] = ("newly_seen" if earlier is None else
                                        "upstream_updated" if earlier["pushed_at"] != row["pushed_at"] else "seen")
        family, status, commit = REVIEWED.get(name, (None, "discovered", None))
        row.update(source_family=family, status=status, reviewed_commit=commit)


def lineages(projects):
    reviewed = {}
    unassigned = []
    for row in projects:
        family = row["source_family"]
        if family is None:
            unassigned.append(row["repository"])
        else:
            reviewed.setdefault(family, []).append(row["repository"])
    return {"reviewed_families": reviewed, "unassigned_projects": unassigned}


def discover(per_query, *, get=urlopen):
    projects = {}
    searches = []
    for query in QUERIES:
        params = urlencode({"q": query, "per_page": per_query, "sort": "updated"})
        request = Request(f"https://api.github.com/search/repositories?{params}", headers={
            "Accept": "application/vnd.github+json", "User-Agent": "pokemon-opponent-discovery",
        })
        try:
            with get(request, timeout=12) as response:
                data = json.load(response)
        except (URLError, TimeoutError, ValueError) as error:
            searches.append({"query": query, "error": str(error)})
            continue
        searches.append({"query": query, "hits": data["total_count"], "partial": data["incomplete_results"]})
        for row in data["items"]:
            if row.get("fork") or row.get("archived"):
                continue
            project = projects.setdefault(row["id"], {
                "repository": row["full_name"], "url": row["html_url"],
                "default_branch": row["default_branch"], "pushed_at": row["pushed_at"],
                "license_hint": (row.get("license") or {}).get("spdx_id"),
                "description": row.get("description"), "queries": [],
            })
            project["queries"].append(query)
    return {"queried_at": datetime.now(timezone.utc).isoformat(), "searches": searches,
            "projects": sorted(projects.values(), key=lambda row: row["repository"].lower())}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--per-query", type=int, default=12)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--papers", action="store_true", help="also query the arXiv primary index")
    args = cli.parse_args()
    if not 1 <= args.per_query <= 25 or args.output.exists():
        cli.error("Use a fresh output path and 1–25 results per query")
    rows = discover(args.per_query)
    prior = json.loads(args.previous.read_text(encoding="utf-8")) if args.previous else {}
    annotate(rows["projects"], prior.get("projects", []))
    rows.update(lineages(rows["projects"]))
    if args.papers:
        rows["paper_scan"], rows["papers"] = discover_papers(args.per_query, prior.get("papers", []))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as target:
        json.dump(rows, target, indent=2, ensure_ascii=False)
        target.write("\n")
    print(f"{len(rows['projects'])} distinct repository candidates")
    print(f"{len(rows['reviewed_families'])} reviewed source families in this scan")
    for search in rows["searches"]:
        if "error" in search:
            print(f"Search failed: {search['error']}")
    if args.papers:
        if "error" in rows["paper_scan"]:
            print(f"arXiv search failed: {rows['paper_scan']['error']}")
        else:
            print(f"{len(rows['papers'])} distinct arXiv candidates")
    if all("error" in search for search in rows["searches"]) and (not args.papers or "error" in rows["paper_scan"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
