import math

import torch

from leworldmodel.models.adaln import AdaLNZero
from leworldmodel.models.attention import AttentionHead, MultiHeadAttention
from leworldmodel.models.transformer import TransformerBlockPredictor


def make_transformer():
    return TransformerBlockPredictor(
        num_heads=2,
        embedding_dim=8,
        QK_dim=4,
        V_dim=4,
        hidden_dim_mlp=16,
        p_dropout=0.1,
    )


def test_attention_head_scales_dot_products():
    head = AttentionHead(embedding_dim=2, QK_dim=2, V_dim=2)
    with torch.no_grad():
        head.W_Q.weight.copy_(torch.eye(2))
        head.W_K.weight.copy_(torch.eye(2))
        head.W_V.weight.copy_(torch.eye(2))

    tokens = torch.eye(2).unsqueeze(0)
    diagonal_weight = math.exp(1 / math.sqrt(2))
    expected = torch.tensor([[[diagonal_weight, 1], [1, diagonal_weight]]])
    expected /= diagonal_weight + 1
    torch.testing.assert_close(head(tokens), expected)


def test_causal_attention_averages_only_the_visible_prefix():
    head = AttentionHead(embedding_dim=2, QK_dim=2, V_dim=2)
    with torch.no_grad():
        head.W_Q.weight.zero_()
        head.W_K.weight.zero_()
        head.W_V.weight.copy_(torch.eye(2))

    tokens = torch.tensor([[[1., -2.], [3., 0.], [8., 8.]]])
    prefix_means = torch.tensor([[[1., -2.], [2., -1.], [4., 2.]]])
    full_mean = torch.tensor([[[4., 2.], [4., 2.], [4., 2.]]])
    torch.testing.assert_close(head(tokens, mask=True), prefix_means)
    torch.testing.assert_close(head(tokens, mask=False), full_mean)


def test_multihead_attention_passes_the_causal_mask_to_its_heads():
    torch.manual_seed(7)
    attention = MultiHeadAttention(num_heads=2, embedding_dim=8, QK_dim=2, V_dim=3)
    tokens = torch.randn(2, 3, 8)
    changed = tokens.clone()
    changed[:, -1] += 3 * torch.arange(8)

    masked = attention(tokens, mask=True)
    assert masked.shape == tokens.shape
    torch.testing.assert_close(masked[:, :-1], attention(changed, mask=True)[:, :-1])
    assert not torch.allclose(attention(tokens)[:, :-1], attention(changed)[:, :-1])


def test_adaln_zero_returns_six_zero_modulations():
    adaln = AdaLNZero(embedding_dim=8)
    actions = torch.ones(2, 3, 8)
    for condition in (actions, -actions):
        modulations = adaln(condition)
        assert len(modulations) == 6
        for modulation in modulations:
            torch.testing.assert_close(modulation, torch.zeros_like(condition), rtol=0, atol=0)


def test_identity_at_initialization():
    torch.manual_seed(10)
    X = torch.randn(2, 3, 8)
    a = torch.randn(2, 3, 8)

    transformer = make_transformer()
    # Both residual branches start with zero gates.
    torch.testing.assert_close(transformer(X, a), X, rtol=0, atol=0)


def test_transformer_responds_to_actions_when_the_mlp_gate_is_open():
    torch.manual_seed(7)
    transformer = make_transformer().eval()
    width = 8
    modulation = transformer.adaln_zero.mlp[-1]
    with torch.no_grad():
        # Set the MLP gate to one and let its shift depend on the action.
        modulation.bias[5 * width:].fill_(1)
        modulation.weight[4 * width:5 * width].copy_(torch.eye(width))

    X = torch.randn(2, 3, width)
    a = torch.zeros_like(X)
    assert not torch.allclose(transformer(X, a), transformer(X, a + 1))
