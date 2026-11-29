from pokemon_agent.research_policy.search_continuation_audit import search_evidence
from pokemon_agent.research_policy.terminal_panel import RESET_MARKER


def test_continuation_uses_current_branch_public_events_and_own_pp():
    view = {"search": {"events": ["|turn|9"]}, "pivot": {
        "protocol_log": ["|turn|3", "|move|p2a: B|Protect|p2a: B", RESET_MARKER, "|request|private"],
        "request": {"active": [{"moves": [{"id": "thunderbolt", "pp": 7}]}, None]},
    }}
    assert search_evidence(view) == {
        "events": ["|turn|3", "|move|p2a: B|Protect|p2a: B"], "force_switch": False,
        "own_pp": [{"thunderbolt": 7}, {}],
    }
