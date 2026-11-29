from io import BytesIO

from pokemon_agent.research_policy.discover_opponents import annotate, discover_papers, lineages


def test_arxiv_discovery_keeps_latest_version_and_reports_updates():
    feed = b"""<feed xmlns="http://www.w3.org/2005/Atom">
        <entry><id>http://arxiv.org/abs/2506.10326v2</id><title>Older title</title></entry>
        <entry><id>http://arxiv.org/abs/2506.10326v3</id><title> Latest   title </title></entry>
        <entry><id>http://arxiv.org/api/error</id><title>API error</title></entry>
        </feed>"""
    scan, results = discover_papers(12, [{"id": "2506.10326", "version": 2}],
                                    get=lambda *_args, **_kwargs: BytesIO(feed))
    assert scan["hits"] == 1
    assert [(r["version"], r["title"], r["change_since_snapshot"]) for r in results] == [
        (3, "Latest title", "updated"),
    ]
    assert results[0]["url"] == "https://arxiv.org/abs/2506.10326v3"


def test_related_repositories_share_one_reviewed_policy_family():
    names = ("caymansimpson/EliteFurretAI", "caymansimpson/reuniclusVGC",
             "willhoop/abra", "unreviewed/new-player")
    rows = [{"repository": name} for name in names]
    annotate(rows, [])
    assert lineages(rows) == {
        "reviewed_families": {"EliteFurretAI": list(names[:2]), "ABRA": [names[2]]},
        "unassigned_projects": [names[3]],
    }
