"""Protect equal-width reply reordering from duplicate actions or dropped mass."""

from pokemon_agent.research_policy.reply_guard import install_reply


def test_counter_absent_from_the_menu_uses_one_slot_at_the_same_weight():
    original, weights = ["a", "b", "c", "d", "e"], [.35, .25, .15, .15, .10]
    updated, mass = install_reply(original, weights, "new", 4)
    assert updated == ["a", "b", "c", "new", "e"]
    assert mass == weights
    assert original == ["a", "b", "c", "d", "e"]


def test_counter_already_in_the_menu_moves_its_weight_without_duplicating_it():
    original, weights = ["a", "b", "c", "d", "e"], [.35, .25, .15, .15, .10]
    updated, mass = install_reply(original, weights, "e", 4)
    assert updated == ["a", "b", "c", "e", "d"]
    assert dict(zip(updated, mass, strict=True)) == dict(zip(original, weights, strict=True))
    assert install_reply(original, weights, "b", 4) == (original, weights)
