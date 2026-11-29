from queue import Queue
from types import SimpleNamespace

import pytest

from pokemon_agent.game import BATTLE, GAME_TYPE, Decision
from pokemon_agent.release_evidence import own_seat, public_protocol
from pokemon_agent.release_live import FullTestingAgent


def test_public_log_uses_only_the_shared_channel_and_resolves_seat():
    raw = {"team": {"p2: fixture": {}}, "protocol_log": [
        "|player|p1|one", "|split|p2", "|-damage|p2a: fixture|89/159",
        "|-damage|p2a: fixture|56/100", '|request|{"side":{}}', "|turn|2",
    ]}
    assert own_seat(raw, None) == "p2"
    assert own_seat({}, 0) == "p1"
    assert public_protocol(raw) == ["|player|p1|one", "|-damage|p2a: fixture|56/100", "|turn|2"]


def test_release_limits_battle_by_bank_then_recovers_after_a_timed_out_worker():
    one = {"type": "doubles_turn", "slot_0": {"type": "pass"}, "slot_1": {"type": "pass"}}
    board = {"opponents": [{}, {}], "active": [{}, {}]}
    decision = Decision(BATTLE, board, (one,), seconds_left=50., bank_seconds_left=.1)
    workers = []

    class Worker:
        def __init__(self, assets):
            workers.append(self)
            self.closed = False
            self.requests = Queue()

        def receive(self, deadline):
            if self.requests.empty():
                return {"ready": True}
            self.requests.get_nowait()
            if len(workers) == 1:
                raise TimeoutError
            return {"source": "showdown", "action": one}

        def close(self):
            self.closed = True

    context = SimpleNamespace(game_type=GAME_TYPE, seat_position=0, tournament_id=None)
    agent = FullTestingAgent("unused", worker_type=Worker)
    try:
        assert agent.choose_decision(decision, {}, [], context) == one
        assert agent.source == "clock_fallback"
        assert not workers[0].closed
        full = Decision(BATTLE, board, (one,), seconds_left=50., bank_seconds_left=10.)
        assert agent.choose_decision(full, {}, [], context) == one
        assert agent.source == "timeout_fallback"
        assert workers[0].closed
        assert agent.choose_decision(full, {}, [], context) == one
        assert agent.source == "showdown"
        with pytest.raises(ValueError, match="Testing"):
            agent.choose_action(None, SimpleNamespace(tournament_id="official"))
    finally:
        agent.close()
    assert workers[-1].closed
