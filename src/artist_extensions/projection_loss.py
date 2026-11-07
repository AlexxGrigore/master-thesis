"""Efficient image-based loss from cumulative directional projections."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


class MultiScaleProjectionLoss(torch.nn.Module):
    """Compare flux images through projections and a robust image pyramid.

    The projection term forms horizontal, vertical, and two diagonal intensity
    marginals, normalizes each to unit mass, and compares their cumulative
    distributions with smooth L1. In one dimension this has the same cumulative
    structure as a Wasserstein distance, but requires only reductions and
    cumulative sums: no transport matrix, sorting, or iterative solver.

    A robust pixel term at the same pyramid scales retains two-dimensional local
    structure that a finite set of projections cannot uniquely identify.

    Parameters
    ----------
    scales : sequence of int
        Square pyramid resolutions.
    scale_weights : sequence of float or None
        Per-scale weights, normalized to sum to one.
    projection_weight : float
        Weight assigned to cumulative projections. The remaining weight is
        assigned to the pixel-pyramid term.
    projection_delta : float
        Smooth-L1 transition for cumulative-distribution differences.
    pixel_delta : float
        Smooth-L1 transition for normalized pixel differences.
    directions : sequence of str
        Any of ``"e"``, ``"u"``, ``"diag_pos"``, and ``"diag_neg"``.
    """

    _VALID_DIRECTIONS = ("e", "u", "diag_pos", "diag_neg")

    def __init__(
        self,
        scales: Sequence[int] = (16, 32, 64),
        scale_weights: Sequence[float] | None = None,
        projection_weight: float = 0.7,
        projection_delta: float = 0.02,
        pixel_delta: float = 0.02,
        directions: Sequence[str] = _VALID_DIRECTIONS,
    ) -> None:
        super().__init__()
        self.scales = tuple(int(scale) for scale in scales)
        if not self.scales or any(scale < 2 for scale in self.scales):
            raise ValueError("scales must contain integers >= 2")
        if not 0.0 <= projection_weight <= 1.0:
            raise ValueError("projection_weight must be in [0, 1]")
        if projection_delta <= 0 or pixel_delta <= 0:
            raise ValueError("robust-loss deltas must be > 0")

        self.directions = tuple(directions)
        if not self.directions or any(
            direction not in self._VALID_DIRECTIONS for direction in self.directions
        ):
            raise ValueError(f"directions must be drawn from {self._VALID_DIRECTIONS}")
        if len(set(self.directions)) != len(self.directions):
            raise ValueError("directions must not contain duplicates")

        if scale_weights is None:
            scale_weights = [1.0] * len(self.scales)
        weights = torch.as_tensor(scale_weights, dtype=torch.float32)
        if (
            weights.numel() != len(self.scales)
            or bool((weights < 0).any())
            or float(weights.sum()) <= 0
        ):
            raise ValueError("scale_weights must be non-negative and match scales")
        self.register_buffer("scale_weights", weights / weights.sum())
        self.projection_weight = float(projection_weight)
        self.projection_delta = float(projection_delta)
        self.pixel_delta = float(pixel_delta)

        # A flattened pixel contributes to exactly one bin for each diagonal.
        # scatter_add is linear in the number of pixels and differentiable with
        # respect to the flux values.
        for scale in self.scales:
            row, col = torch.meshgrid(
                torch.arange(scale), torch.arange(scale), indexing="ij"
            )
            self.register_buffer(f"_diag_pos_{scale}", (row + col).reshape(1, -1))
            self.register_buffer(
                f"_diag_neg_{scale}",
                (row - col + scale - 1).reshape(1, -1),
            )

    @staticmethod
    def _normalize_image(image: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Remove a constant background and peak-normalize each image."""
        image = image.clamp_min(0.0)
        image = image - image.amin(dim=(-2, -1), keepdim=True)
        return image / image.amax(dim=(-2, -1), keepdim=True).clamp_min(eps)

    @staticmethod
    def _normalize_projection(
        projection: torch.Tensor, eps: float = 1e-8
    ) -> torch.Tensor:
        """Normalize an intensity marginal to unit mass."""
        return projection / projection.sum(dim=-1, keepdim=True).clamp_min(eps)

    def _diagonal_projection(
        self, image: torch.Tensor, scale: int, direction: str
    ) -> torch.Tensor:
        """Sum image intensity into positive- or negative-diagonal bins."""
        batch = image.shape[0]
        index = getattr(self, f"_{direction}_{scale}").expand(batch, -1)
        projection = image.new_zeros((batch, 2 * scale - 1))
        return projection.scatter_add(1, index, image.reshape(batch, -1))

    def _projection(
        self, image: torch.Tensor, scale: int, direction: str
    ) -> torch.Tensor:
        """Calculate one directional intensity marginal."""
        if direction == "e":
            return image.sum(dim=-2)
        if direction == "u":
            return image.sum(dim=-1)
        return self._diagonal_projection(image, scale, direction)

    @staticmethod
    def _smooth_l1_mean(difference: torch.Tensor, delta: float) -> torch.Tensor:
        """Return per-sample smooth-L1 means with zero at equality."""
        absolute = difference.abs()
        loss = torch.where(
            absolute < delta,
            0.5 * difference.square() / delta,
            absolute - 0.5 * delta,
        )
        return loss.mean(dim=tuple(range(1, loss.ndim)))

    def _projection_loss(
        self, prediction: torch.Tensor, target: torch.Tensor, scale: int
    ) -> torch.Tensor:
        """Compare cumulative directional marginals at one scale."""
        losses = []
        for direction in self.directions:
            pred_projection = self._normalize_projection(
                self._projection(prediction, scale, direction)
            )
            target_projection = self._normalize_projection(
                self._projection(target, scale, direction)
            )
            # The final CDF entry is identically one and contains no signal.
            difference = (
                pred_projection.cumsum(dim=-1)[..., :-1]
                - target_projection.cumsum(dim=-1)[..., :-1]
            )
            losses.append(self._smooth_l1_mean(difference, self.projection_delta))
        return torch.stack(losses, dim=0).mean(dim=0)

    def forward(
        self, prediction: torch.Tensor, ground_truth_flux: torch.Tensor
    ) -> torch.Tensor:
        """Return one projection-and-pixel image loss per sample."""
        if prediction.shape != ground_truth_flux.shape:
            raise ValueError("prediction and ground_truth_flux must have equal shapes")
        if prediction.ndim != 3:
            raise ValueError("flux tensors must have shape [N,H,W]")

        prediction = self._normalize_image(prediction)
        target = self._normalize_image(
            ground_truth_flux.to(
                device=prediction.device, dtype=prediction.dtype
            ).detach()
        )
        per_scale = []
        for scale in self.scales:
            pred_scale = F.adaptive_avg_pool2d(
                prediction.unsqueeze(1), (scale, scale)
            ).squeeze(1)
            target_scale = F.adaptive_avg_pool2d(
                target.unsqueeze(1), (scale, scale)
            ).squeeze(1)
            projection = self._projection_loss(pred_scale, target_scale, scale)
            pixel = self._smooth_l1_mean(pred_scale - target_scale, self.pixel_delta)
            per_scale.append(
                self.projection_weight * projection
                + (1.0 - self.projection_weight) * pixel
            )

        stacked = torch.stack(per_scale, dim=0)
        weights = self.scale_weights.to(dtype=stacked.dtype).view(-1, 1)
        return (weights * stacked).sum(dim=0)
