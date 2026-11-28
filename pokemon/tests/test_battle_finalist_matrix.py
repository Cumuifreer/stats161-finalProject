import numpy as np
import torch

from pokemon_agent.research_policy.battle_finalist_matrix_audit import paired_effects, score
from pokemon_agent.research_policy.battle_finalist_head import encode
from pokemon_agent.research_policy.battle_finalist_matrix_fit import Context, TerminalHead, aggregate, inputs, table
from pokemon_agent.research_policy.battle_finalist_matrix_review import MatrixReview
from pokemon_agent.research_policy.battle_finalist_variance import components
from pokemon_agent.research_policy.pikapro_entities import INPUTS, EntityPolicy


def position():
    anchor = np.full((1, 2, 4, 4), .5)
    alternative = np.full((1, 2, 4, 4), .5)
    alternative[:, 0, :, :2] = 1.
    alternative[:, 1, :, :2] = 0.
    alternative[:, 0, :, 2:] = 0.
    alternative[:, 1, :, 2:] = 1.
    slot = {"type": "move", "move_id": "protect", "target": 0}
    reply = {"slot_0": slot, "slot_1": {"type": "pass"}}
    return {"seat": "p1", "obs": [0.], "indices": [2, 3], "moves": [{}, {}],
            "mean_search": [0., -.10], "worst_search": [0., -.10], "search": [[0., -.10]],
            "worlds": [{"weights": [.75, .25], "terminal": np.concatenate((anchor, alternative)).tolist(),
                        "replies": [reply, reply], "reply_indices": [0, 1],
                        "seeds": [[i, 1, 2, 3] for i in range(4)],
                        "public_lineups": [["ironhands"], ["amoonguss"]]}]}


def test_selection_reuses_replies_but_never_its_scoring_draws():
    rules, eligible = score(position())
    assert eligible
    assert rules["weighted_mean"] == [(1, .25, [-.25]*4), (0, 0., [0.]*4)]
    assert rules["all_replies"] == [(0, 0., [0.]*4)] * 2


def test_encoding_preserves_marginal_effect_and_alternative_mask():
    frame = position()
    cards = [{"species": name, "moves": ["Protect"]} for name in ("Amoonguss", "Iron Hands")]
    data = table([frame], Context(cards), "cpu")
    actual = aggregate(data["target"], data)
    expected = torch.tensor([0.25, .25, -.25, -.25])
    assert torch.equal(actual[0, 1], expected)
    assert data["eligible"][0].tolist() == [True, True, False, False, False]
    difference, weights, _, _ = paired_effects(frame)
    assert np.array_equal(weights, [.75, .25])
    assert difference.shape == (2, 2, 4, 4)


def test_online_context_matches_training_features():
    frame = position() | {"obs": [0.] * INPUTS}
    cards = [{"species": name, "moves": ["Protect"]} for name in ("Amoonguss", "Iron Hands")]
    advisor = MatrixReview.__new__(MatrixReview)
    advisor.context = Context(cards)
    advisor.arm = "conditioned"
    advisor.body = EntityPolicy(INPUTS, 4, 16, 1).eval()
    advisor.head = TerminalHead(2 * 16 + 4 + advisor.context.width).eval()
    with torch.inference_mode():
        advisor.head.net[-1].weight.fill_(.01)
        data = table([frame], advisor.context, "cpu")
        common = encode(advisor.body, [frame], data["obs"], data["action"])
        rows = torch.arange(len(data["owner"]))
        batched = aggregate(advisor.head(inputs(common, data, rows, advisor.arm)), data)[0, :2]
        world = frame["worlds"][0]
        labels = [({"lineups": world["public_lineups"]}, world["replies"], world["weights"])]
        online = advisor(np.asarray(frame["obs"], dtype=np.float32), frame["indices"],
                         np.asarray(frame["search"]), frame["seat"], labels)
        assert np.allclose(online, batched.numpy(), atol=2e-6)


def test_variance_separates_one_players_style_from_random_draws():
    style = np.asarray([0., 0., .5, .5])[None, :, None]
    draw = np.asarray([0., .5, 0., .5])[None, None, :]
    decomposed = components(style + draw, np.asarray([1.]), [1])
    assert np.array_equal(decomposed, [0., 0., .0625, 0., 0., .0625])
