from types import SimpleNamespace

import torch

from leworldmodel.rollout import rollout


class HistoryPredictor:
    E_pos = torch.zeros(1, 2, 1)

    def __call__(self, Z, A):
        assert Z.shape == A.shape
        return Z + A.cumsum(dim=1)


def test_rollout_advances_and_truncates_action_history_with_latents():
    model = SimpleNamespace(predictor=HistoryPredictor())
    Z = torch.tensor([[[2.], [3.]]])
    A_past = torch.tensor([[[10.]]])
    A_future = torch.tensor([[[1.], [2.], [3.]]])

    # The two actions presented at each step are (10, 1), (1, 2), and (2, 3).
    expected = torch.tensor([[[14.], [17.], [22.]]])
    torch.testing.assert_close(rollout(model, Z, A_past, A_future), expected, rtol=0, atol=0)


def test_rollout_starts_with_empty_history_and_keeps_batches_independent():
    model = SimpleNamespace(predictor=HistoryPredictor())
    Z = torch.tensor([[[2.]], [[10.]]])
    A_past = torch.empty(2, 0, 1)
    A_future = torch.tensor([[[1.], [2.], [3.]], [[-2.], [1.], [1.]]])

    expected = torch.tensor([[[3.], [6.], [11.]], [[8.], [7.], [9.]]])
    torch.testing.assert_close(rollout(model, Z, A_past, A_future), expected, rtol=0, atol=0)


def test_rollout_embeds_actions_once_for_the_official_model_interface():
    model = SimpleNamespace(
        predictor=SimpleNamespace(pos_embedding=torch.zeros(1, 2, 1)),
        action_encoder=lambda A: 2 * A,
        predict=HistoryPredictor(),
    )
    Z = torch.tensor([[[1.]]])
    A_past = torch.empty(1, 0, 1)
    A_future = torch.tensor([[[2.], [3.]]])

    # The predictor sees [4] first and [4, 6] next.
    expected = torch.tensor([[[5.], [15.]]])
    torch.testing.assert_close(rollout(model, Z, A_past, A_future), expected, rtol=0, atol=0)
