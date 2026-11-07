"""Tests for the multi-scale cumulative-projection flux loss."""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

from artist_extensions.projection_loss import MultiScaleProjectionLoss


def _spot(size: int = 64) -> torch.Tensor:
    image = torch.zeros(1, size, size)
    image[:, 24:40, 24:40] = 1.0
    return image


def test_identical_images_have_zero_loss() -> None:
    """Every component has a physical zero at image equality."""
    loss = MultiScaleProjectionLoss(scales=(16, 32))
    image = _spot()
    value = loss(image, image)
    torch.testing.assert_close(value, torch.zeros_like(value), atol=1e-8, rtol=0)


def test_loss_increases_for_larger_spot_translations() -> None:
    """Cumulative projections provide a broad displacement signal."""
    loss = MultiScaleProjectionLoss(scales=(16, 32))
    image = _spot()
    values = [
        loss(image, torch.roll(image, shift, dims=2)).item() for shift in (0, 2, 6, 12)
    ]
    assert values == sorted(values)
    assert values[-1] > values[1] > 0


def test_diagonal_projections_resolve_equal_axis_marginals() -> None:
    """Diagonal views distinguish images with equal row/column projections."""
    first = torch.zeros(1, 16, 16)
    second = torch.zeros_like(first)
    first[0, 4, 4] = first[0, 11, 11] = 1.0
    second[0, 4, 11] = second[0, 11, 4] = 1.0

    axis_only = MultiScaleProjectionLoss(
        scales=(16,),
        scale_weights=(1.0,),
        projection_weight=1.0,
        directions=("e", "u"),
    )
    four_directions = MultiScaleProjectionLoss(
        scales=(16,),
        scale_weights=(1.0,),
        projection_weight=1.0,
    )
    assert axis_only(first, second).item() == pytest.approx(0.0, abs=1e-8)
    assert four_directions(first, second).item() > 0


def test_loss_is_invariant_to_global_intensity_gain() -> None:
    """Camera/ray-tracer gain mismatch does not become a shape residual."""
    loss = MultiScaleProjectionLoss(scales=(16, 32))
    image = _spot()
    value = loss(7.0 * image, 0.3 * image)
    assert value.item() == pytest.approx(0.0, abs=1e-7)


def test_gradient_is_finite_and_points_toward_target() -> None:
    """A gradient step lowers the loss for a displaced smooth spot."""
    coords = torch.linspace(-1.0, 1.0, 64)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    prediction = torch.exp(-((xx - 0.2) ** 2 + yy**2) / 0.08).unsqueeze(0)
    target = torch.exp(-((xx + 0.2) ** 2 + yy**2) / 0.08).unsqueeze(0)
    prediction.requires_grad_()
    loss = MultiScaleProjectionLoss(scales=(16, 32))

    before = loss(prediction, target)
    gradient = torch.autograd.grad(before, prediction)[0]
    assert torch.isfinite(gradient).all()
    after = loss((prediction - 0.1 * gradient).detach(), target)
    assert after.item() < before.item()
