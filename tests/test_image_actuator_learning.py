"""Invariants of the shared two-actuator correction network."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from image_actuator_learning.model import ImageActuatorCorrection, inject_angles


def test_zero_start_bounds_and_only_angle_entries_change():
    """The network starts at the calibration and cannot modify other entries."""
    torch.manual_seed(7)
    model = ImageActuatorCorrection()
    images, context = torch.rand(3, 2, 64, 64), torch.randn(3, 35)
    assert torch.equal(model(images, context), torch.zeros(3, 2))
    with torch.no_grad():
        model.head[-1].bias.fill_(100)
    angles = model(images, context)
    assert torch.all(angles.abs() <= 0.003)
    theta = torch.randn(3, 24)
    corrected = inject_angles(theta, angles)
    assert torch.equal(corrected[:, :13], theta[:, :13])
    assert torch.equal(corrected[:, 15:], theta[:, 15:])
    corrected[:, 13:15].sum().backward()
    assert model.head[-1].bias.grad is not None


def test_injection_preserves_gradient_exactly():
    """The physical parameter interface must not detach neural corrections."""
    angles = torch.tensor([0.001, -0.002], requires_grad=True)
    theta = torch.zeros(24)
    corrected = inject_angles(theta, angles)
    (3 * corrected[13] + 7 * corrected[14]).backward()
    torch.testing.assert_close(angles.grad, torch.tensor([3.0, 7.0]))


def test_context_and_images_both_influence_output_after_initialization():
    """Both branches remain connected after the zero-initialized head learns."""
    model = ImageActuatorCorrection()
    with torch.no_grad():
        model.head[-1].weight.normal_(std=0.1)
    images = torch.rand(2, 2, 64, 64, requires_grad=True)
    context = torch.randn(2, 35, requires_grad=True)
    model(images, context).sum().backward()
    for gradient in (images.grad, context.grad):
        assert torch.isfinite(gradient).all()
        assert gradient.abs().sum() > 0
