"""Practice regressions using the observed utterances and scripted LLM decisions."""

import json
from dataclasses import replace

import pytest

from agent.agent import MyAgent, Notebook
from tests.test_my_agent import CTX, FakeLLM, state


REPORTS = [
    "I suspect Player1 because my investigation revealed they are a wolf.",
    "I investigated Player1 and found they are a wolf, so I vote to eliminate them.",
    "I investigated Player1 and they are a wolf, so I vote for Player1.",
    "I am the seer; I investigated Player1 and they are a wolf, so I vote for Player1.",
]
PLEDGE = "Player4, you voted with the crowd on Player0 and now pivot to Player3 with no evidence. I will vote Player4 — your Day 1 vote and this deflection don't add up."
SECOND_PLEDGE = ("Player5's story shifted: Day 1 they said Player0 was a villager, now they claim a wolf "
                 "check on Player1. That's convenient timing, not evidence. I'll vote Player5.")


@pytest.mark.parametrize("report", REPORTS + [
    "I investigated Player1 and they're a wolf.",
    "I investigated Player1 and they’re a wolf.",
    "I suspect Player1 because my investigation revealed he's a wolf.",
    "I investigated Player1 and she’s a wolf.",
    "I investigated Player1; they're a wolf.",
])
def test_implicit_first_person_seer_report_survives_flip_and_remains_a_public_claim(report):
    book = Notebook()
    book.update(state("Your role: VILLAGER"), [{"from": "Player0", "text": report}])
    assert book.claim_reports == {0: {1: {"wolf"}}}
    assert book.summary()["public_reports_by_revealed_seer"] is None

    after = state("Your role: VILLAGER", dead=[{"player": "Bot0", "role": "seer", "day": 1, "cause": "vote"}])
    book.update(after, [{"from": "Player0", "text": report}])
    assert book.summary()["public_reports_by_revealed_seer"] == {0: {1: ["wolf"]}}
    assert 0 < book.wolf_probs()[1] < 1


def test_conditional_quoted_and_negated_statements_are_not_seer_reports():
    book = Notebook()
    book.update(state("Your role: VILLAGER"), [
        {"from": "Player0", "text": "If I investigated Player1 and found they are a wolf, I'd reveal."},
        {"from": "Player3", "text": 'Player0 said "I investigated Player1 and found they are a wolf."'},
        {"from": "Player4", "text": "I investigated Player1 and found they are not a wolf."},
        {"from": "Player6", "text": "I investigated Player1 and found they are a wolf?"},
        {"from": "Player6", "text": "I am the seer; I investigated Player1 and they are a wolf if I read that correctly."},
        {"from": "Player5", "text": "I investigated Player1 and they're not a wolf."},
        {"from": "Player5", "text": "I investigated Player1 and they're a wolf?"},
    ])
    assert not book.claim_reports


@pytest.mark.parametrize("size", [7, 14])
def test_second_practice_reports_enter_the_model_notebook_before_and_after_seer_flip(size):
    model = FakeLLM({"action_id": "3", "reasoning_summary": ""})
    agent = MyAgent(model, record=False, log=lambda _: None)
    obs = "Your role: WOLF\nYour fellow wolves: Player1"
    before = state(obs, size=size, legal=["3", "6"], msgs=[
        (5, "I investigated Player0 and they are a villager, so I suspect Player1 as the likely wolf."),
        (5, REPORTS[-1]),
    ])
    agent.choose_action(before, CTX)
    flipped = state(obs, size=size, legal=["3", "6"], alive=set(range(size)) - {1, 5}, dead=[
        {"player": "Bot1", "role": "wolf", "day": 2, "cause": "vote"},
        {"player": "Bot5", "role": "seer", "day": 3, "cause": "night_kill"},
    ])
    flipped.raw["game_state"]["day"] = 3
    agent.choose_action(flipped, CTX)

    def notebook(messages):
        content = messages[0]["content"].split("Your notebook (facts and explicitly labelled estimates/claims):\n", 1)[1]
        return json.JSONDecoder().raw_decode(content)[0]

    unverified, revealed = (notebook(messages) for messages in model.calls)
    expected = {"5": {"0": ["villager"], "1": ["wolf"]}}
    assert unverified["public_claim_reports_unverified"] == expected
    assert unverified["public_reports_by_revealed_seer"] is None
    assert revealed["my_allies"] == [1]
    assert revealed["public_reports_by_revealed_seer"] == expected


def test_past_game_lesson_with_literal_seats_is_kept_out_of_current_prompt(tmp_path, monkeypatch):
    from agent import agent as mod

    lessons = tmp_path / "lessons.md"
    lessons.write_text("- Day 2: vote Player1.\n- Verify the published record.")
    monkeypatch.setattr(mod, "LESSONS_FILE", lessons)
    model = FakeLLM({"action_id": "4", "reasoning_summary": ""})
    MyAgent(model, record=False, log=lambda _: None).choose_action(state("Your role: WOLF", legal=["3", "4"]), CTX)
    system = model.calls[0][0]["content"]
    assert "Verify the published record." in system and "Day 2: vote Player1." not in system
    assert "Day 2: vote Player1." in lessons.read_text()


class ScriptedLLM(FakeLLM):
    def __init__(self, answers):
        super().__init__(None)
        self.answers = iter(answers)

    def complete_structured(self, messages, name, schema, timeout=None):
        self.calls.append((list(messages), name, schema))
        return next(self.answers)


@pytest.fixture
def vote_log(tmp_path, monkeypatch):
    from agent import agent as mod

    monkeypatch.setattr(mod, "LOG_DIR", tmp_path)
    def last_vote():
        return json.loads(next(tmp_path.glob("*.jsonl")).read_text().splitlines()[-1])

    return last_vote


@pytest.mark.parametrize("size", [7, 14])
@pytest.mark.parametrize(("source", "ref", "expected"), [
    ("settled_vote", 0, "Vote evidence could not be verified."),
    ("public_chat", 0, "Day 1 public chat, Player0 (seq 0):"),
    ("public_commitment", 0, "Vote evidence could not be verified."),
    ("public_commitment", 1, "Day 1 public vote commitment, Player4 (seq 1):"),
])
def test_day_one_accusations_are_not_votes_or_pledges(size, source, ref, expected, vote_log):
    # c69abea9, lines 47 and 80. Add one genuine pledge as a positive control.
    model = ScriptedLLM([{
        "action_id": "3",
        "reasoning_summary": "Player3 is the consensus target with the most votes against them, "
                             "and eliminating a unique plurality avoids a no-elimination day. "
                             "I'll join the viable wagon rather than split the vote.",
        "vote_evidence": {"source": source, "day": 1, "ref": ref},
    }])
    day = state("Your role: VILLAGER", size=size, legal=["3", str(size)], msgs=[
        (0, "I suspect Player3 because they've stayed silent and offered no reasoning."),
        (4, "I will vote Player3."),
    ])
    day.raw["game_state"]["day"] = 1
    out = MyAgent(model, log=lambda _: None).choose_action(day, CTX)
    assert out.action.action_id == "3" and len(model.calls) == 1
    assert vote_log()["extra"].startswith(expected)
    assert "most votes" not in vote_log()["extra"]
    _, _, schema = model.calls[0]
    assert "vote_evidence" in schema["required"]


@pytest.mark.parametrize("size", [7, 14])
@pytest.mark.parametrize(("day", "expected"), [
    (2, "Vote evidence could not be verified."),
    (1, "Day 1 settled ballot: Player3 voted for Player0."),
])
def test_accurate_prediction_still_needs_a_settled_ballot_to_cite_votes(size, day, expected, vote_log):
    # 9ef7a0cb, lines 114, 143 and 150. The Day 2 prediction came true after voting.
    model = ScriptedLLM([
        {"decision": "end", "message": "", "recipient": None},
        {"action_id": "2",
         "reasoning_summary": "Player2 is the consensus target with votes from Player3, Player4, and Player6, "
                              "so joining the wagon keeps me aligned with the table and avoids drawing suspicion.",
         "vote_evidence": {"source": "settled_vote", "day": day, "ref": 3}},
    ])
    agent = MyAgent(model, log=lambda _: None)
    obs = "Your role: WOLF\nYour fellow wolves: Player4"
    context = replace(CTX, seat_position=5)
    discussion = state(obs, size=size, phase="messaging")
    discussion.raw["your_position"] = 5
    agent.choose_message(discussion, context)
    move = state(obs, size=size, legal=["2", "3"], msgs=[
        (3, "I suspect Player2 because they voted for the eliminated Player0 and haven't given a clear reason."),
    ], votes=[{"day": 1, "votes": {"Bot3": "Bot0"}}])
    move.raw["your_position"] = 5
    out = agent.choose_action(move, context)
    assert out.action.action_id == "2" and len(model.calls) == 2
    assert vote_log()["extra"] == expected


@pytest.mark.parametrize("size", [7, 14])
@pytest.mark.parametrize(("day", "expected"), [
    (2, "Vote evidence could not be verified."),
    (1, "Day 1 public chat, Player1 (seq 1):"),
])
def test_vote_checks_chat_day_and_keeps_contracted_report_after_transcript_rolls(size, day, expected, vote_log):
    # 92f292b2, lines 30, 63, 97 and 147. Player1's quoted message was from Day 1.
    model = ScriptedLLM([
        {"decision": "end", "message": "", "recipient": None},
        {"action_id": "1",
         "reasoning_summary": "Player1 voted for the confirmed villager Player0 and pushed hardest against them, "
                              "and their Day 2 messages are self-contradictory noise. I'll vote Player1.",
         "vote_evidence": {"source": "public_chat", "day": day, "ref": 1}},
    ])
    agent = MyAgent(model, log=lambda _: None)
    obs = "Your role: VILLAGER"
    first = state(obs, size=size, phase="messaging", msgs=[
        (3, "I investigated Player0 and they're a villager, so I suspect Player3 as the most likely wolf."),
        (1, "I suspect Player1 because their silence seems odd for a town member."),
    ])
    first.raw["game_state"]["day"] = 1
    agent.choose_message(first, CTX)
    history_with_new_chat = [(3, ""), (1, "")] + [(4, "I suspect Player1.")] * 29
    second = state(obs, size=size, legal=["1", "4"], msgs=history_with_new_chat, alive=set(range(size)) - {0, 3}, dead=[
        {"player": "Bot0", "role": "villager", "day": 1, "cause": "vote"},
        {"player": "Bot3", "role": "seer", "day": 2, "cause": "night_kill"},
    ], votes=[{"day": 1, "votes": {"Bot1": "Bot0"}}])
    out = agent.choose_action(second, CTX)
    assert out.action.action_id == "1" and len(model.calls) == 2
    vote = vote_log()
    assert vote["extra"].startswith(expected)
    assert vote["notes"]["public_reports_by_revealed_seer"] == {"3": {"0": ["villager"]}}
    user = json.loads(model.calls[1][0][1]["content"])
    assert 0 not in {m["seq"] for m in user["recent_messages"]}


def wolf_day(phase, **kwargs):
    return state("Your role: WOLF\nYour fellow wolves: Player4", phase=phase, **kwargs)


@pytest.mark.parametrize("size", [7, 14])
@pytest.mark.parametrize(("pledge", "target"), [
    (PLEDGE, 4), (SECOND_PLEDGE, 5), (SECOND_PLEDGE.replace("I'll", "I’ll"), 5),
])
def test_ballot_rejects_unexplained_switch_from_accepted_public_pledge(size, pledge, target):
    model = ScriptedLLM([
        {"decision": "send", "message": pledge, "recipient": None},
        {"action_id": "3", "reasoning_summary": "Player3 has been quiet."},
        {"action_id": str(target), "reasoning_summary": "Maintaining the public pledge."},
    ])
    agent = MyAgent(model, record=False, log=lambda _: None)
    assert agent.choose_message(wolf_day("messaging", size=size), CTX).content == pledge
    final = agent.choose_action(wolf_day("moving", size=size, legal=["3", str(target), str(size)],
                                         msgs=[(2, pledge)]), CTX)
    assert final.action.action_id == str(target)
    assert len(model.calls) == 3
    question = json.loads(model.calls[1][0][1]["content"])
    assert question["vote_commitment"]["target"] == target
    system = model.calls[1][0][0]["content"]
    assert '"my_allies": [4]' in system and '"4": 1.0' in system


def test_conditional_contractions_do_not_bind_the_ballot():
    book = Notebook()
    book.update(wolf_day("moving"), [
        {"from": "Player2", "text": "I'll vote Abstain unless someone has a concrete reason."},
        {"from": "Player3", "text": "I'll vote Player5 if new evidence points there."},
    ])
    assert not book.current_intents()


@pytest.mark.parametrize("quote_index,valid", [(2, True), (0, False), (3, False)])
def test_switch_requires_relevant_new_public_evidence(quote_index, valid):
    prior = "I suspect Player3 because they're quiet."
    later = "I will vote Player3. Their new statement contradicts yesterday's ballot."
    willingness = {"action_id": "3", "reasoning_summary": "", "vote_change_chat_seq": quote_index,
                   "vote_change_reason": "A new voter joined Player3 and cited yesterday's record."}
    model = ScriptedLLM([
        {"decision": "end", "message": "", "recipient": None},
        willingness,
        {"action_id": "4", "reasoning_summary": ""},
    ])
    agent = MyAgent(model, record=False, log=lambda _: None)
    agent.choose_message(wolf_day("messaging", msgs=[(6, prior)]), CTX)
    move = wolf_day("moving", legal=["3", "4"], msgs=[
        (6, prior), (2, PLEDGE), (5, later), (6, prior),
    ])
    out = agent.choose_action(move, CTX)
    assert out.action.action_id == ("3" if valid else "4")
    assert len(model.calls) == (2 if valid else 3)


def test_unsubmitted_speech_does_not_bind_the_ballot():
    model = ScriptedLLM([
        {"decision": "send", "message": PLEDGE, "recipient": None},
        {"action_id": "3", "reasoning_summary": ""},
    ])
    agent = MyAgent(model, record=False, log=lambda _: None)
    agent.choose_message(wolf_day("messaging"), CTX)
    out = agent.choose_action(wolf_day("moving", legal=["3", "4"]), CTX)
    assert out.action.action_id == "3"
    assert "vote_commitment" not in json.loads(model.calls[-1][0][1]["content"])


def test_later_public_pledge_supersedes_prior_one_and_retraction_clears_it():
    first = "I will vote Player4. What's your read?"
    second = "I will vote Player3. Player5 has changed sides."
    book = Notebook()
    base = state("Your role: WOLF\nYour fellow wolves: Player4")
    messages = [{"from": "Player2", "text": first, "seq": 4}]
    book.update(base, messages)
    assert book.current_intents() == {2: 4}
    messages.append({"from": "Player2", "text": second, "seq": 6})
    book.update(base, messages)
    assert book.current_intents() == {2: 3}
    messages.append({"from": "Player2", "text": "I withdraw my vote pledge.", "seq": 7})
    book.update(base, messages)
    assert not book.current_intents()


def test_reconnected_ballot_has_no_pledge_from_undated_history():
    model = FakeLLM({"action_id": "3", "reasoning_summary": ""})
    agent = MyAgent(model, record=False, log=lambda _: None)
    out = agent.choose_action(wolf_day("moving", legal=["3", "4"], msgs=[(2, PLEDGE)]), CTX)
    assert out.action.action_id == "3"
    assert "vote_commitment" not in json.loads(model.calls[0][1]["content"])


def test_recovered_older_pledge_does_not_undo_newer_retraction():
    book = Notebook()
    base = wolf_day("moving")
    messages = [{"from": "Player2", "text": "I withdraw my vote pledge.", "seq": 8}]
    book.update(base, messages)
    messages.append({"from": "Player2", "text": "I will vote Player4.", "seq": 5})
    book.update(base, messages)
    assert not book.current_intents()
