from pokemon_agent.research_policy.alphamon_opponent import AlphaMonCourse


def test_alpha_projects_both_targets_from_the_acting_seat():
    enemy = {"type": "move", "move_id": "fakeout", "target": 2}
    ally = {"type": "move", "move_id": "pollenpuff", "target": -1}
    legal = {"slot_0": enemy, "slot_1": ally}
    incorrect = legal | {"slot_1": ally | {"target": 1}}
    native = {"[SIDE_A]": {"type": "move", "move": "MOVE:FAKE_OUT", "target_player": "[P1]", "target_side": "[SIDE_B]"},
              "[SIDE_B]": {"type": "move", "move": "MOVE:POLLEN_PUFF", "target_player": "[P2]", "target_side": "[SIDE_A]"}}
    assert AlphaMonCourse.project([{"slot_actions": native}], [incorrect, legal], "turn", "p2") == (legal, "native_joint")
    native["[SIDE_A]"]["tera"] = "TYPE:FIRE"
    assert AlphaMonCourse.project([{"slot_actions": native}], [incorrect, legal], "turn", "p2") == (None, "local_fallback")


def test_alpha_preview_preserves_a_course_order_with_the_native_leads():
    wrong = {"bring": ["A", "B", "C", "D"], "leads": ["C", "D"]}
    correct = {"bring": ["B", "A", "D", "C"], "leads": ["B", "A"]}
    projected = [{"action": "Leads: A, B | Back: C, D"}]
    assert AlphaMonCourse.project(projected, [wrong, correct], "teampreview", "p1") == (correct, "native_preview")
