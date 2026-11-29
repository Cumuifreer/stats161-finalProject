import torch

from pokemon_agent.research_policy.joint_reply_net import conditional_loss
from pokemon_agent.research_policy.response_coverage import conditional_reply


def test_conditional_loss_compares_only_legal_uncovered_actions():
    actions = torch.zeros(2, 5, 3)
    actions[:, :, 2] = torch.tensor([0., 1 / 3, 2 / 3, 1., 0.])
    legal = torch.tensor([[True, True, True, True, False]]).expand(2, -1)
    logits = torch.tensor([[20., 22., 0., 2., 23.], [20., 22., 0., 2., 23.]], requires_grad=True)
    loss, outside, masked = conditional_loss(logits, actions, legal, torch.tensor([1, 3]), 2)
    assert outside.tolist() == [False, True]
    assert loss[0].item() == 0 and torch.isfinite(loss).all()
    assert masked[1].argmax().item() == 3
    loss.sum().backward()
    assert logits.grad[0].abs().sum().item() == 0
    assert logits.grad[1, [0, 1, 4]].abs().sum().item() == 0


def test_same_width_reply_retains_a_higher_probability_existing_action():
    def action(target):
        return {"slot_0": {"type": "move", "move_id": "fakeout", "target": target},
                "slot_1": {"type": "pass"}}

    menu = [action(1), action(2), action(0)]
    shortlist = menu[:2]
    auxiliary = torch.tensor([0., 0., 9.])
    assert conditional_reply(shortlist, [.8, .2], 2, menu, torch.tensor([1., 0., -4.]), auxiliary) is None
    assert conditional_reply(shortlist, [.8, .2], 2, menu, torch.tensor([1., 0., 4.]), auxiliary) == menu[2]
    assert conditional_reply(menu, [.7, .2, .1], 3, menu, auxiliary, auxiliary) is None
