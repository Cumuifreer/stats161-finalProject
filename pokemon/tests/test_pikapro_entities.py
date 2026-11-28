import torch

from pokemon_agent.research_policy.pikapro_entities import EntityPolicy, FactorizedEntityPolicy, INPUTS, ROW


def test_entity_policy_reads_public_rows_and_supports_single_decisions():
    torch.manual_seed(19)
    model = EntityPolicy(INPUTS, 5, 32, 2).eval()
    board = torch.zeros(INPUTS)
    board[:4] = torch.tensor([1., 1., 0., .8])
    unseen = board.clone()
    unseen[8*ROW+3] = .5
    with torch.inference_mode():
        single, value = model(board)
        logits, values = model(torch.stack((board, unseen)))
    assert single.shape == (5,)
    assert value.shape == ()
    assert logits.shape == (2, 5) and values.shape == (2,)
    torch.testing.assert_close(single, logits[0])
    torch.testing.assert_close(logits[0], logits[1])
    torch.testing.assert_close(values[0], values[1])


def test_factored_head_preserves_joint_slot_order_and_separate_preview():
    model = FactorizedEntityPolicy(INPUTS, 1089, 32, 1).eval()
    with torch.inference_mode():
        model.marginals.weight.zero_()
        model.marginals.bias.zero_()
        model.marginals.bias[5] = 2.
        model.marginals.bias[27 + 11] = 3.
        model.compatibility.weight.zero_()
        model.compatibility.bias.zero_()
        model.policy.weight.zero_()
        model.policy.bias.zero_()
        model.policy.bias[20] = 6.
        logits, _ = model(torch.zeros(2, INPUTS))
    assert logits.shape == (2, 1089)
    assert logits[0, :729].argmax().item() == 5 * 27 + 11
    assert logits[0, 729:].argmax().item() == 20
