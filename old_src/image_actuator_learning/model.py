"""Small shared CNN with physical context and two bounded angle outputs."""

import torch
from torch import nn
from torch.nn import functional as F


class ImageActuatorCorrection(nn.Module):
    """Map paired images and 35 standardized scalars to two angles in radians."""

    def __init__(self, bound_mrad: float = 3.0) -> None:
        super().__init__()
        self.image = nn.Sequential(
            nn.Conv2d(2, 8, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(256, 32),
            nn.SiLU(),
        )
        self.context = nn.Sequential(
            nn.Linear(35, 32),
            nn.SiLU(),
            nn.Linear(32, 16),
            nn.SiLU(),
        )
        self.head = nn.Sequential(nn.Linear(48, 16), nn.SiLU(), nn.Linear(16, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("bound", torch.tensor(bound_mrad / 1000.0))
        self.register_buffer("context_mean", torch.zeros(35))
        self.register_buffer("context_std", torch.ones(35))

    def forward(self, images: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Return [B,2] radians from [B,2,H,W] images and [B,35] context."""
        if images.ndim != 4 or images.shape[1] != 2:
            raise ValueError("Expected paired images [B,2,H,W]")
        if context.shape != (images.shape[0], 35):
            raise ValueError("Expected context [B,35]")
        images = F.adaptive_avg_pool2d(images, (64, 64))
        scalar = (context - self.context_mean) / self.context_std
        features = torch.cat((self.image(images), self.context(scalar)), dim=-1)
        return self.bound * torch.tanh(self.head(features))


def inject_angles(theta: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Add two residuals only at calibration indices 13:15, preserving gradients."""
    return theta + F.pad(angles, (13, 9))
