import torch

from leworldmodel.models.action_embedder import ActionEmbedder
from leworldmodel.models.encoder import Encoder
from leworldmodel.models.loss import lewm_loss
from leworldmodel.models.model import LeWorldModel
from leworldmodel.models.predictor import Predictor
from leworldmodel.models.vision_transformer import VisionTransformer


def vit_params(embedding_dim=8):
    return {
        "num_layers": 1,
        "patch_size": 4,
        "image_size": 8,
        "num_heads": 2,
        "embedding_dim": embedding_dim,
        "QK_dim": 4,
        "V_dim": 4,
        "hidden_dim_mlp": 16,
    }


def predictor_params():
    return {
        "num_layers": 1,
        "num_heads": 2,
        "embedding_dim": 192,
        "QK_dim": 4,
        "V_dim": 4,
        "hidden_dim_mlp": 16,
        "p_dropout": 0.0,
        "frame_skip": 2,
        "action_dim": 2,
        "hidden_dim_proj": 16,
        "N": 3,
    }


def test_vit_cls_vector_responds_to_image_patches():
    torch.manual_seed(7)
    vit = VisionTransformer(**vit_params()).eval()
    images = torch.zeros(2, 3, 8, 8)
    changed = images.clone()
    changed[0, :, :4, :4] = 1

    cls = vit(images)
    changed_cls = vit(changed)
    assert cls.shape == (2, 8)
    assert not torch.allclose(cls[0], changed_cls[0])
    torch.testing.assert_close(cls[1], changed_cls[1])


def test_encoder_preserves_batch_and_embedding_dimensions():
    torch.manual_seed(7)
    encoder = Encoder(**vit_params(), hidden_dim_proj=16).eval()
    images = torch.randn(3, 3, 8, 8)

    embeddings = encoder(images)
    assert embeddings.shape == (3, 8)
    torch.testing.assert_close(encoder(images[:1]), embeddings[:1])


def test_action_embedder_projects_each_action_block_independently():
    torch.manual_seed(7)
    embedder = ActionEmbedder(frame_skip=2, action_dim=2, input_dim=4, hidden_dim=8, output_dim=6)
    actions = torch.randn(2, 3, 4)
    changed = actions.clone()
    changed[:, 1] += 2

    embedded = embedder(actions)
    changed_embedded = embedder(changed)
    assert embedded.shape == (2, 3, 6)
    torch.testing.assert_close(embedded[:, [0, 2]], changed_embedded[:, [0, 2]])
    assert not torch.allclose(embedded[:, 1], changed_embedded[:, 1])


def test_predictor_accepts_initial_and_full_context():
    torch.manual_seed(7)
    predictor = Predictor(**predictor_params()).eval()
    Z = torch.randn(2, 3, 192)
    A = torch.randn(2, 3, 4)

    full = predictor(Z, A)
    initial = predictor(Z[:, :1], A[:, :1])
    assert full.shape == (2, 3, 192)
    torch.testing.assert_close(initial, full[:, :1])


def test_conditioned_predictor_is_causal_in_eval_mode():
    torch.manual_seed(7)
    predictor = Predictor(**predictor_params()).eval()
    width = 192
    modulation = predictor.transformer_blocks[0].adaln_zero.mlp[-1]
    with torch.no_grad():
        # Enable attention and make its input shift depend on actions.
        modulation.bias[2 * width:3 * width].fill_(1)
        modulation.weight[width:2 * width].copy_(torch.eye(width))

    Z = torch.randn(2, 3, width)
    A = torch.randn(2, 3, 4)
    changed_Z = Z.clone()
    changed_A = A.clone()
    changed_Z[:, -1] += torch.arange(width)
    changed_A[:, -1] += 5

    original = predictor(Z, A)
    torch.testing.assert_close(original[:, :-1], predictor(changed_Z, changed_A)[:, :-1])
    assert not torch.allclose(original[:, -1], predictor(Z, changed_A)[:, -1])


def test_world_model_forward_and_loss_backward():
    torch.manual_seed(7)
    model = LeWorldModel(
        params_encoder={**vit_params(embedding_dim=192), "hidden_dim_proj": 16},
        params_predictor=predictor_params(),
    )
    images = torch.randn(2, 4, 3, 8, 8)
    actions = torch.randn(2, 3, 4)

    Z, Z_pred = model(images, actions)
    assert Z.shape == (2, 4, 192)
    assert Z_pred.shape == (2, 3, 192)
    loss = lewm_loss(Z, Z_pred)
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()

    for weight in (
        model.encoder.vit.linear.weight,
        model.predictor.proj.proj[-1].weight,
        model.predictor.transformer_blocks[0].adaln_zero.mlp[-1].weight,
    ):
        assert weight.grad is not None
        assert torch.isfinite(weight.grad).all()
        assert torch.count_nonzero(weight.grad) > 0
