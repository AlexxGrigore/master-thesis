"""Regression checks for opt-in contour corrections used by blocking studies."""

import pathlib
import sys

import pytest
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import artist_extensions.contour_loss as module


def test_edge_threshold_is_independent():
    """Retain old defaults while allowing a separate Sobel-response threshold."""
    assert module.ContourExtractor(tau=0.58).edge_threshold == 0.58
    extractor = module.ContourExtractor(tau=0.58, edge_threshold=0.1)
    assert extractor.tau == 0.58
    assert extractor.edge_threshold == 0.1
    with pytest.raises(ValueError):
        module.ContourExtractor(edge_threshold=0)


def test_squared_dice_identical_sobel_has_zero_loss_and_gradient(monkeypatch):
    """Self-matching unrestricted edge amplitudes must be a stationary minimum."""
    monkeypatch.setattr(
        module,
        "bitmap_coordinates_to_target_coordinates",
        lambda **kwargs: kwargs["bitmap_coordinates"],
    )
    target = torch.zeros(1, 16, 16)
    target[:, 4, 3:12] = 2.5
    target[:, 5, 3:12] = 0.8
    pred = target.clone().requires_grad_()
    loss = module.WortbergContourLoss(torch.nn.Identity(), 0, 0, dice_mode="squared")
    value, _ = loss(
        pred,
        target,
        torch.zeros_like(target),
        module.contour_center_of_mass(target),
        torch.tensor([0]),
        torch.tensor([16, 16]),
        None,
        torch.device("cpu"),
    )
    assert value.item() == pytest.approx(0, abs=1e-7)
    value.sum().backward()
    assert torch.allclose(pred.grad, torch.zeros_like(pred), atol=1e-7)
    shifted = target.roll(2, dims=-1)
    worse, _ = loss(
        shifted,
        target,
        torch.zeros_like(target),
        module.contour_center_of_mass(target),
        torch.tensor([0]),
        torch.tensor([16, 16]),
        None,
        torch.device("cpu"),
    )
    assert 0 < worse.item() <= 1


def test_legacy_mode_preserved(monkeypatch):
    """The historical formula remains explicitly reproducible."""
    monkeypatch.setattr(
        module,
        "bitmap_coordinates_to_target_coordinates",
        lambda **kwargs: kwargs["bitmap_coordinates"],
    )
    target = torch.ones(1, 4, 4) * 2
    loss = module.WortbergContourLoss(torch.nn.Identity(), 0, 0)
    value, _ = loss(
        target,
        target,
        target * 0,
        module.contour_center_of_mass(target),
        torch.tensor([0]),
        torch.tensor([4, 4]),
        None,
        torch.device("cpu"),
    )
    assert value.item() == pytest.approx(-1)
