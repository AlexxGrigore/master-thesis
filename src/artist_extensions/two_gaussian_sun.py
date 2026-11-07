"""A sun whose ray offsets follow a mix of two Gaussians: a narrow core and a wide halo.

ARTIST's ``Sun`` draws every ray's angular offset (up, east) from ONE isotropic Gaussian, so a
single width sets both the bright core and the wings of the flux spot. Real PAINT spots are
less peaked in the centre and carry more light in a ring around it than one Gaussian can make.
Here a share ``1 - w`` of the rays gets an offset of width ``sigma_core`` and a share ``w`` one
of width ``sigma_halo`` (per axis, like ARTIST's covariance).

Only the distribution the offsets are drawn from changes: ``get_distortions`` returns the same
tensors as ARTIST's ``Sun``, so the ray tracer, blocking and kinematics are untouched. The
offsets are sampled constants (as in ARTIST, which uses ``sample()``), so gradients to the
kinematics flow exactly as before, and there is no gradient to the sun parameters.
"""

from __future__ import annotations

import torch
from artist.scene.light_source import LightSource
from artist.scene.sun import Sun
from artist.util.env import get_device


class TwoGaussianSun(Sun):
    """Sun with ray offsets from ``(1 - w) N(0, sigma_core^2) + w N(0, sigma_halo^2)`` per axis.

    Parameters
    ----------
    number_of_rays : int
        Rays sent out per heliostat surface point.
    sigma_core_mrad : float
        Per-axis standard deviation of the core [mrad].
    sigma_halo_mrad : float
        Per-axis standard deviation of the halo [mrad].
    halo_share : float
        Share of the rays in the halo, in [0, 1].
    device : torch.device | None
        Device for the distribution parameters.
    """

    def __init__(
        self,
        number_of_rays: int,
        sigma_core_mrad: float,
        sigma_halo_mrad: float,
        halo_share: float,
        device: torch.device | None = None,
    ) -> None:
        LightSource.__init__(self, number_of_rays=number_of_rays)
        device = get_device(device=device)
        w = float(min(max(halo_share, 0.0), 1.0))
        self.number_of_rays = number_of_rays
        self.distribution_parameters = {
            "distribution_type": "two_gaussian",
            "sigma_core_mrad": float(sigma_core_mrad),
            "sigma_halo_mrad": float(sigma_halo_mrad),
            "halo_share": w,
        }
        weights = torch.tensor([1.0 - w, w], dtype=torch.float, device=device).clamp_min(1e-9)
        scales = torch.tensor([[sigma_core_mrad] * 2, [sigma_halo_mrad] * 2], dtype=torch.float,
                              device=device) / 1000.0
        self.distribution = torch.distributions.MixtureSameFamily(
            torch.distributions.Categorical(probs=weights),
            torch.distributions.Independent(
                torch.distributions.Normal(torch.zeros_like(scales), scales), 1),
        )

    def rms_mrad(self) -> float:
        """Per-axis RMS width of the mixture [mrad] (what a single Gaussian of equal spread would use)."""
        p = self.distribution_parameters
        w = p["halo_share"]
        return float(((1 - w) * p["sigma_core_mrad"] ** 2 + w * p["sigma_halo_mrad"] ** 2) ** 0.5)


def apply_two_gaussian_sun(scenario, n_rays: int, sigma_core_mrad: float, sigma_halo_mrad: float,
                           halo_share: float, device: torch.device) -> None:
    """Replace the scenario's sun with a ``TwoGaussianSun`` (counterpart of ``apply_sunshape``)."""
    scenario.light_sources.light_source_list[0] = TwoGaussianSun(
        number_of_rays=n_rays, sigma_core_mrad=sigma_core_mrad, sigma_halo_mrad=sigma_halo_mrad,
        halo_share=halo_share, device=device)
    scenario.set_number_of_rays(n_rays)
