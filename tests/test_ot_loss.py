"""Numerical tests for the flux-image optimal-transport loss."""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

from artist_extensions.loss_functions_ext import robust_reduce_centered
from artist_extensions.ot_loss import SinkhornOTLoss


def _square_flux(size: int = 32) -> torch.Tensor:
    flux = torch.zeros(1, size, size)
    flux[:, 10:20, 10:20] = 1.0
    return flux


def test_sinkhorn_divergence_is_zero_for_identical_images() -> None:
    """Debiasing removes the entropic self-cost."""
    loss = SinkhornOTLoss(grid_sizes=(8, 16), n_iters=60)
    flux = _square_flux()
    value = loss(flux, flux, torch.tensor([8.0, 7.0]))
    torch.testing.assert_close(value, torch.zeros_like(value), atol=1e-7, rtol=0)


def test_sinkhorn_divergence_increases_with_translation() -> None:
    """The loss supplies a useful spatial gradient before image overlap."""
    loss = SinkhornOTLoss(grid_sizes=(16, 32), n_iters=60)
    flux = _square_flux()
    dimensions = torch.tensor([8.0, 7.0])
    values = [
        loss(flux, torch.roll(flux, shift, dims=2), dimensions).item()
        for shift in (0, 2, 4, 6)
    ]
    assert values == sorted(values)
    assert values[-1] > values[1] > 0


def test_unbalanced_loss_accepts_missing_mass() -> None:
    """Marginal relaxation makes missing mass cheaper than near-balanced OT."""
    flux = _square_flux()
    occluded = flux.clone()
    occluded[:, :, 15:] = 0
    dimensions = torch.tensor([8.0, 7.0])
    unbalanced = SinkhornOTLoss(grid_sizes=16, mass_regularization=0.1, n_iters=100)(
        flux, occluded, dimensions
    )
    near_balanced = SinkhornOTLoss(
        grid_sizes=16, mass_regularization=10.0, n_iters=100
    )(flux, occluded, dimensions)
    assert torch.isfinite(unbalanced).all()
    assert 0 < unbalanced.item() < near_balanced.item()


def test_sinkhorn_envelope_gradient_matches_finite_difference() -> None:
    """Detached converged potentials retain the correct input gradient."""
    torch.manual_seed(2)
    loss = SinkhornOTLoss(
        grid_sizes=8,
        epsilon=0.03,
        mass_regularization=0.2,
        n_iters=300,
    ).double()
    prediction = (torch.rand(1, 8, 8, dtype=torch.double) + 0.2).requires_grad_()
    target = torch.rand(1, 8, 8, dtype=torch.double) + 0.2
    dimensions = torch.tensor([8.0, 7.0], dtype=torch.double)

    value = loss(prediction, target, dimensions)
    value.backward()
    index = (0, 3, 4)
    analytical = prediction.grad[index].item()

    step = 1e-4
    plus = prediction.detach().clone()
    minus = prediction.detach().clone()
    plus[index] += step
    minus[index] -= step
    finite_difference = (
        (loss(plus, target, dimensions) - loss(minus, target, dimensions)) / (2 * step)
    ).item()
    assert analytical == pytest.approx(finite_difference, rel=1e-5, abs=1e-8)


@pytest.mark.parametrize("mode", ["huber", "soft_l1"])
def test_robust_centered_reduction_preserves_common_descent(mode: str) -> None:
    """Robust weighting must still lower the objective if all losses fall."""
    offset = torch.tensor(2.0, requires_grad=True)
    per_sample = offset + torch.tensor([0.0, 0.1, 0.2, 8.0])
    reduced = robust_reduce_centered(per_sample, mode=mode, delta_std=1.5)
    reduced.backward()
    assert offset.grad is not None
    assert offset.grad.item() == pytest.approx(1.0)
