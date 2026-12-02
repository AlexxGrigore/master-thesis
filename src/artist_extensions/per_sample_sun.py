"""A Gaussian sun whose width can differ per active heliostat row, i.e. per sample in a mini-batch.

ARTIST's ``Sun`` draws the ray offsets of all active heliostats from ONE Gaussian. In single-heliostat
training every sample of a mini-batch is one active row (the heliostat replicated), so one sun width
applies to the whole batch. Calibration photos are taken at different times with different sun
widths; this sun scales the offsets row by row.

The offsets are drawn exactly like ARTIST (``sample()`` of a Gaussian, same shape and seed), with a
1 mrad per-axis standard deviation, then multiplied by each row's width in mrad. A Gaussian scaled by
``s`` is a Gaussian of width ``s``, so a row with width ``s`` gets the same offsets as ARTIST's
``Sun`` with covariance ``(s / 1000)^2`` and the same seed. Offsets are constants (no gradient), as in
ARTIST.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
from artist.scene.sun import Sun
from artist.util.env import get_device


class PerSampleSun(Sun):
    """Gaussian sun with a width per active heliostat row.

    Parameters
    ----------
    number_of_rays : int
        Rays sent out per heliostat surface point.
    default_std_mrad : float
        Per-axis standard deviation used when no per-row widths are set [mrad].
    device : torch.device | None
        Device for the distribution parameters.
    """

    def __init__(self, number_of_rays: int, default_std_mrad: float, device: torch.device | None = None) -> None:
        device = get_device(device=device)
        super().__init__(
            number_of_rays=number_of_rays,
            distribution_parameters={"distribution_type": "normal", "mean": 0.0, "covariance": 1e-6},
            device=device,
        )
        self.default_std_mrad = float(default_std_mrad)
        self.row_std_mrad: torch.Tensor | None = None
        self.table: dict[str, float] | None = None  # {sample_key(sun direction): width mrad}
        self._device = device

    def set_rows_for(self, incident_ray_directions: torch.Tensor) -> None:
        """Per-row widths looked up in ``table`` for these sun directions, in active-row order
        (no-op without a table); rows not in the table get the default width."""
        if not self.table:
            return
        from blocking_study.blocking_utils import sample_key
        rays = incident_ray_directions.reshape(-1, incident_ray_directions.shape[-1])
        self.set_row_widths([self.table.get(sample_key(r), self.default_std_mrad) for r in rays])

    def set_row_widths(self, std_mrad: Sequence[float] | None) -> None:
        """Set the per-row widths [mrad] for the next ray tracer (None: default width for every row)."""
        self.row_std_mrad = (None if std_mrad is None
                             else torch.tensor(list(std_mrad), dtype=torch.float, device=self._device))

    def get_distortions(
        self,
        number_of_points: int,
        number_of_active_heliostats: int,
        random_seed: int = 7,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Offsets like ``Sun.get_distortions``, scaled per active row.

        Parameters
        ----------
        number_of_points : int
            The number of points on the heliostat from which rays are reflected.
        number_of_active_heliostats : int
            The number of active heliostat rows.
        random_seed : int
            The random seed to enable result replication (default: 7).

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The distortion in north and up direction, each [rows, rays, points].
        """
        u, e = super().get_distortions(number_of_points, number_of_active_heliostats, random_seed)
        rows = self.row_std_mrad
        if rows is None or rows.numel() != number_of_active_heliostats:
            scale = torch.full((number_of_active_heliostats,), self.default_std_mrad, device=u.device)
        else:
            scale = rows.to(u.device)
        scale = scale.view(-1, 1, 1)
        return u * scale, e * scale
