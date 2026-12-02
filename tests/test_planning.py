from types import SimpleNamespace

import pytest
import torch

from leworldmodel.planning.cem import cem
from leworldmodel.planning.cost import latent_cost
from leworldmodel.planning.mppi import mppi
from leworldmodel.rollout import rollout


class Integrator:
    E_pos = torch.zeros(1, 2, 1)

    def __call__(self, Z, A):
        return Z + A


def test_latent_cost_uses_only_the_terminal_state():
    trajectories = torch.tensor([[[10., 10.], [2., -1.]], [[-9., 7.], [5., 1.]]])
    goal = torch.tensor([2., -1.])
    expected = torch.tensor([0., 13.])

    torch.testing.assert_close(latent_cost(trajectories, goal), expected, rtol=0, atol=0)
    trajectories[:, 0] *= -10
    torch.testing.assert_close(latent_cost(trajectories, goal), expected, rtol=0, atol=0)


def test_cem_improves_terminal_cost_on_an_integrator():
    torch.manual_seed(7)
    model = SimpleNamespace(predictor=Integrator())
    Z = torch.zeros(1, 1, 1)
    A_past = torch.empty(1, 0, 1)
    goal = torch.tensor([0.6])

    plan = cem(model, Z, A_past, goal, H=2, n_samples=64, n_elites=8, n_iters=5)
    planned = rollout(model, Z, A_past, plan.unsqueeze(0))
    baseline = rollout(model, Z, A_past, torch.zeros(1, 2, 1))
    assert plan.shape == (2, 1)
    assert latent_cost(planned, goal).item() < 0.1 * latent_cost(baseline, goal).item()


def test_unbounded_mppi_improves_terminal_cost_on_an_integrator():
    torch.manual_seed(7)
    model = SimpleNamespace(predictor=Integrator())
    Z = torch.zeros(1, 1, 1)
    A_past = torch.empty(1, 0, 1)
    goal = torch.tensor([0.6])

    plan = mppi(model, Z, A_past, goal, H=2, n_samples=64, n_iters=5,
                temperature=0.1, sampling_std=0.5)
    planned = rollout(model, Z, A_past, plan.unsqueeze(0))
    baseline = rollout(model, Z, A_past, torch.zeros(1, 2, 1))
    assert plan.shape == (2, 1)
    assert latent_cost(planned, goal).item() < 0.1 * latent_cost(baseline, goal).item()


@pytest.mark.parametrize(
    ("solver", "options"),
    [(cem, {"n_elites": 8}), (mppi, {"temperature": 0.1, "sampling_std": 0.5})],
    ids=["cem", "mppi"],
)
def test_bounded_planner_preserves_warm_start(solver, options):
    torch.manual_seed(7)
    model = SimpleNamespace(predictor=Integrator())
    Z = torch.zeros(1, 1, 1)
    A_past = torch.empty(1, 0, 1)
    # The goal is unreachable within the bounds, so clipping is consequential.
    goal = torch.tensor([2.0])
    low = torch.tensor([-0.2])
    high = torch.tensor([0.4])
    warm_start = torch.full((2, 1), 0.2)
    original = warm_start.clone()

    plan = solver(
        model, Z, A_past, goal, H=2, n_samples=64, n_iters=5,
        action_low=low, action_high=high, mu_init=warm_start, **options,
    )
    assert plan.shape == warm_start.shape
    assert torch.isfinite(plan).all()
    assert (plan >= low - 1e-6).all()
    assert (plan <= high + 1e-6).all()
    torch.testing.assert_close(warm_start, original, rtol=0, atol=0)


def test_mppi_equal_cost_ess_matches_sample_count_without_changing_the_plan():
    def hold_position(Z, A):
        return Z

    hold_position.E_pos = torch.zeros(1, 2, 1)
    model = SimpleNamespace(predictor=hold_position)
    Z = torch.zeros(1, 1, 1)
    A_past = torch.empty(1, 0, 1)
    goal = torch.tensor([1.0])
    options = {"H": 2, "n_samples": 8, "n_iters": 3}
    ess = []

    torch.manual_seed(7)
    with_diagnostics = mppi(model, Z, A_past, goal, diagnostics=ess, **options)
    torch.manual_seed(7)
    without_diagnostics = mppi(model, Z, A_past, goal, **options)

    assert ess == [8.0, 8.0, 8.0]
    torch.testing.assert_close(with_diagnostics, without_diagnostics, rtol=0, atol=0)
