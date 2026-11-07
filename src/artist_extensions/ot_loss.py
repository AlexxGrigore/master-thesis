"""Multi-scale unbalanced optimal transport for flux-image calibration.

The measured and ray-traced flux maps are treated as non-negative measures on
the physical target plane. Unlike balanced OT, unbalanced OT may leave flux
unmatched, which is essential when blocking removes part of a measured spot.
The returned quantity is a debiased Sinkhorn divergence, so an image compared
with itself has zero loss despite entropic regularization.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


class SinkhornOTLoss(torch.nn.Module):
    """Multi-scale unbalanced Sinkhorn divergence between flux images.

    Parameters
    ----------
    grid_sizes : int or sequence of int
        Coarse target grids. Multiple grids give a coarse-to-fine objective.
    scale_weights : sequence of float or None
        Mixing weights for ``grid_sizes``. They are normalized to sum to one.
    epsilon : float
        Entropic regularization relative to the squared target diagonal.
    mass_regularization : float
        KL marginal-relaxation strength relative to the squared target
        diagonal. Larger values approach balanced OT; smaller values tolerate
        more missing mass.
    n_iters : int
        Generalized Sinkhorn iterations per transport solve.

    Notes
    -----
    ``target_dimensions`` passed to :meth:`forward` contains physical target
    width and height in metres. The cost is computed in that metric and divided
    by the squared diagonal, keeping hyperparameters transferable between
    target sizes while respecting their aspect ratio.
    """

    def __init__(
        self,
        grid_sizes: int | Sequence[int] = (16, 32),
        scale_weights: Sequence[float] | None = None,
        epsilon: float = 0.02,
        mass_regularization: float = 0.1,
        n_iters: int = 40,
    ) -> None:
        super().__init__()
        if isinstance(grid_sizes, int):
            grid_sizes = (grid_sizes,)
        self.grid_sizes = tuple(int(size) for size in grid_sizes)
        if not self.grid_sizes or any(size < 2 for size in self.grid_sizes):
            raise ValueError("grid_sizes must contain integers >= 2")
        if epsilon <= 0 or mass_regularization <= 0:
            raise ValueError("epsilon and mass_regularization must be > 0")
        if n_iters < 1:
            raise ValueError("n_iters must be >= 1")

        if scale_weights is None:
            scale_weights = [1.0] * len(self.grid_sizes)
        weights = torch.as_tensor(scale_weights, dtype=torch.float32)
        if (
            weights.numel() != len(self.grid_sizes)
            or bool((weights < 0).any())
            or float(weights.sum()) <= 0
        ):
            raise ValueError("scale_weights must be non-negative and match grid_sizes")
        self.register_buffer("scale_weights", weights / weights.sum())
        self.epsilon = float(epsilon)
        self.mass_regularization = float(mass_regularization)
        self.n_iters = int(n_iters)

        # Squared normalized coordinate differences are scaled by physical
        # target dimensions at run time.
        for size in self.grid_sizes:
            coords = (torch.arange(size, dtype=torch.float32) + 0.5) / size - 0.5
            gy, gx = torch.meshgrid(coords, coords, indexing="ij")
            points = torch.stack([gy.reshape(-1), gx.reshape(-1)], dim=-1)
            delta = points[:, None, :] - points[None, :, :]
            self.register_buffer(f"_du2_{size}", delta[..., 0].square())
            self.register_buffer(f"_de2_{size}", delta[..., 1].square())

    @staticmethod
    def _to_measure(
        flux: torch.Tensor, grid_size: int, eps: float = 1e-8
    ) -> torch.Tensor:
        """Convert ``[N,H,W]`` flux to non-negative, non-unit-mass measures.

        Peak normalization removes the unknown camera/ray-tracer gain. There
        is deliberately no sum normalization: the area under the normalized
        spot remains visible, allowing partial occlusion to remove mass.
        """
        x = F.adaptive_avg_pool2d(
            flux.clamp_min(0.0).unsqueeze(1), (grid_size, grid_size)
        ).squeeze(1)
        peak = x.amax(dim=(-2, -1), keepdim=True).clamp_min(eps)
        x = x / peak
        return x.reshape(x.shape[0], -1) / float(grid_size * grid_size)

    def _cost(
        self,
        grid_size: int,
        target_dimensions: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Return batched physical squared-distance costs, diagonal-normalized."""
        dims = target_dimensions.to(device=self.scale_weights.device, dtype=dtype)
        if dims.ndim == 1:
            dims = dims.unsqueeze(0)
        width = dims[:, 0].clamp_min(1e-8)
        height = dims[:, 1].clamp_min(1e-8)
        diagonal2 = width.square() + height.square()
        de2 = getattr(self, f"_de2_{grid_size}").to(dtype=dtype)
        du2 = getattr(self, f"_du2_{grid_size}").to(dtype=dtype)
        return (
            width[:, None, None].square() * de2 + height[:, None, None].square() * du2
        ) / diagonal2[:, None, None]

    @torch.no_grad()
    def _potentials(
        self, a: torch.Tensor, b: torch.Tensor, cost: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute generalized log-domain Sinkhorn dual potentials."""
        eps = self.epsilon
        rho = self.mass_regularization
        relaxation = rho / (rho + eps)
        log_a = torch.log(a.clamp_min(1e-12))
        log_b = torch.log(b.clamp_min(1e-12))
        f = torch.zeros_like(a)
        g = torch.zeros_like(b)
        for _ in range(self.n_iters):
            f = (
                relaxation
                * eps
                * (log_a - torch.logsumexp((g.unsqueeze(1) - cost) / eps, dim=2))
            )
            g = (
                relaxation
                * eps
                * (log_b - torch.logsumexp((f.unsqueeze(2) - cost) / eps, dim=1))
            )
        return f, g

    def _dual_value(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        cost: torch.Tensor,
        *,
        a_live: bool,
        b_live: bool,
    ) -> torch.Tensor:
        """Evaluate the unbalanced dual with envelope-theorem gradients."""
        with torch.no_grad():
            f, g = self._potentials(a.detach(), b.detach(), cost.detach())
        rho = self.mass_regularization
        eps = self.epsilon
        a_eval = a if a_live else a.detach()
        b_eval = b if b_live else b.detach()
        marginal_a = -rho * (a_eval * torch.expm1((-f / rho).clamp(max=50.0))).sum(
            dim=-1
        )
        marginal_b = -rho * (b_eval * torch.expm1((-g / rho).clamp(max=50.0))).sum(
            dim=-1
        )
        coupling = -eps * torch.exp(
            ((f.unsqueeze(2) + g.unsqueeze(1) - cost) / eps).clamp(max=50.0)
        ).sum(dim=(1, 2))
        return marginal_a + marginal_b + coupling

    def _divergence(
        self, a: torch.Tensor, b: torch.Tensor, cost: torch.Tensor
    ) -> torch.Tensor:
        """Debias entropic unbalanced OT; gradients flow only to ``a``."""
        cross = self._dual_value(a, b, cost, a_live=True, b_live=False)
        self_a = self._dual_value(a, a, cost, a_live=True, b_live=True)
        self_b = self._dual_value(b, b, cost, a_live=False, b_live=False)
        return cross - 0.5 * self_a - 0.5 * self_b

    def forward(
        self,
        prediction: torch.Tensor,
        ground_truth_flux: torch.Tensor,
        target_dimensions: torch.Tensor,
    ) -> torch.Tensor:
        """Return the per-sample multi-scale Sinkhorn divergence.

        Parameters
        ----------
        prediction, ground_truth_flux : torch.Tensor
            Predicted and measured flux images, shape ``[N,H,W]``.
        target_dimensions : torch.Tensor
            Physical ``(width, height)`` for each sample, shape ``[N,2]`` or
            one shared pair with shape ``[2]``.
        """
        if prediction.shape != ground_truth_flux.shape:
            raise ValueError("prediction and ground_truth_flux must have equal shapes")
        if prediction.ndim != 3:
            raise ValueError("flux tensors must have shape [N,H,W]")
        if target_dimensions.ndim == 2 and target_dimensions.shape[0] not in (
            1,
            prediction.shape[0],
        ):
            raise ValueError(
                "target_dimensions must have one row per sample or one shared row"
            )

        terms = []
        gt = ground_truth_flux.to(device=prediction.device, dtype=prediction.dtype)
        dimensions = target_dimensions.to(
            device=prediction.device, dtype=prediction.dtype
        )
        for size in self.grid_sizes:
            a = self._to_measure(prediction, size)
            b = self._to_measure(gt.detach(), size)
            cost = self._cost(size, dimensions, prediction.dtype)
            terms.append(self._divergence(a, b, cost))
        stacked = torch.stack(terms, dim=0)
        weights = self.scale_weights.to(dtype=stacked.dtype).view(-1, 1)
        return (weights * stacked).sum(dim=0)
