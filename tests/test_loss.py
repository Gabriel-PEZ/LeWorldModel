import torch

from leworldmodel.models.loss import SIGReg, lewm_loss


def test_sigreg_on_collapsed_latents_matches_the_trapezoidal_integral():
    torch.manual_seed(7)
    Z = torch.zeros(3, 2, 4)
    points = torch.linspace(0, 3, 5)
    gaussian = torch.exp(-points.square() / 2)
    # The empirical characteristic function is 1 when every latent is zero.
    expected = 2 * Z.shape[0] * torch.trapezoid(gaussian * (1 - gaussian).square(), points)

    actual = SIGReg(Z, M=8, a=0, b=3, J=5, lamb=1)
    torch.testing.assert_close(actual, expected)


def test_sigreg_is_seeded_and_has_finite_nonzero_gradients():
    torch.manual_seed(7)
    Z = torch.randn(3, 2, 4, requires_grad=True)

    torch.manual_seed(13)
    first = SIGReg(Z, M=8, a=0, b=3, J=5, lamb=1)
    torch.manual_seed(13)
    second = SIGReg(Z, M=8, a=0, b=3, J=5, lamb=1)
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    assert torch.isfinite(first)

    first.backward()
    assert Z.grad is not None
    assert torch.isfinite(Z.grad).all()
    assert torch.count_nonzero(Z.grad) > 0


def test_lewm_loss_combines_next_step_mse_and_weighted_sigreg():
    torch.manual_seed(7)
    Z = torch.randn(2, 3, 4)
    Z_pred = torch.randn(2, 2, 4)
    lamb_reg = 0.2
    expected_mse = (Z_pred - Z[:, 1:]).square().mean()

    torch.manual_seed(13)
    expected_sigreg = SIGReg(Z, M=1024, a=0.0, b=3.0, J=17, lamb=1.0)
    torch.manual_seed(13)
    actual = lewm_loss(Z, Z_pred, lamb_reg=lamb_reg)
    torch.testing.assert_close(actual, expected_mse + lamb_reg * expected_sigreg)
