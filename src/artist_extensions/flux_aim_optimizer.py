"""Loss-agnostic aim point optimization: motor positions that produce a desired flux distribution.

ARTIST ships `artist.optim.AimPointOptimizer`, but its training loop only assembles a total loss
inside `if isinstance(loss_definition, KLDivergenceLoss)`; with any other loss the backward pass
runs on the initial `torch.inf` placeholder, so pixel / focal-spot losses are defined but not
usable. This module re-implements the loop so any loss can drive it, and applies the SAME
constraints to every loss, which is what makes a loss comparison fair.

Kept from ARTIST:
  * optimizing motor positions (not aim points), so the result is directly executable;
  * the tanh reparameterization `motors = initial + tanh(p) * scale`, so heliostats with very
    different motor ranges receive comparable relative updates from one learning rate;
  * penalties on peak flux density, spillage and total power on target.

Here the scale is set physically: tanh = +-1 moves that heliostat's spot by `travel_m` on the
target, measured with the forward kinematics, so one learning rate suits every heliostat.

The optimization is deliberately plain (Adam + cosine decay, fixed penalty weights) rather than
ARTIST's augmented Lagrangian, so that differences between runs come from the loss under test.
"""
from __future__ import annotations

import logging
from collections.abc import Callable

import torch
import torch.nn.functional as F

from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from artist.scene import Sun

log = logging.getLogger(__name__)


class FluxAimOptimizer:
    """Optimize the motor positions of a heliostat group towards a target flux distribution.

    Parameters
    ----------
    scenario : Scenario
        Scenario holding the heliostat group and the tower.
    heliostat_group : HeliostatGroup
        The group whose motor positions are optimized.
    incident_ray_direction : torch.Tensor
        Sun to heliostat direction. Shape ``[4]``.
    target_area_index : int
        Target area the flux is formed on.
    target_flux : torch.Tensor
        Desired flux density in W/m^2. Shape ``[H, W]``.
    dni : float
        Direct normal irradiance in W/m^2.
    max_flux_density : float
        Local flux density limit in W/m^2 (the overheating constraint).
    active_mask : torch.Tensor | None
        Which heliostats take part (default: all, once each). Shape ``[n_heliostats]``.
    rays : int | None
        Rays per surface point; None keeps the scenario's setting.
    travel_m : float
        Movement on the target that the tanh parameter range corresponds to.
    sunshapes : list[float] | None
        Per-heliostat calibrated sunshape std in mrad. ARTIST holds ONE light source per scenario,
        so with this set each heliostat is traced separately with its own sun and the bitmaps are
        summed. None traces the whole group at once with the scenario's light source.
    weights : dict[str, float] | None
        Penalty weights ``peak``, ``spill`` and ``power``; the same for every loss.
    """

    def __init__(
        self,
        scenario,
        heliostat_group,
        incident_ray_direction: torch.Tensor,
        target_area_index: int,
        target_flux: torch.Tensor,
        dni: float = 1000.0,
        max_flux_density: float = 1.0e5,
        active_mask: torch.Tensor | None = None,
        rays: int | None = None,
        travel_m: float = 3.0,
        sunshapes: list[float] | None = None,
        weights: dict[str, float] | None = None,
        bitmap_resolution: torch.Tensor | None = None,
        random_seed: int = 7,
        device: torch.device | None = None,
    ) -> None:
        self.device = device or torch.device("cpu")
        self.scenario = scenario
        self.hg = heliostat_group
        self.sun = incident_ray_direction.view(1, 4).to(self.device)
        self.target_index = target_area_index
        self.target_flux = target_flux.to(self.device)
        self.dni = dni
        self.max_flux_density = max_flux_density
        self.random_seed = random_seed
        self.sunshapes = sunshapes
        self.weights = {"peak": 1.0, "spill": 1.0, "power": 1.0, **(weights or {})}
        if rays is not None:
            scenario.set_number_of_rays(rays)

        n = heliostat_group.number_of_heliostats
        self.mask = (
            active_mask.to(self.device)
            if active_mask is not None
            else torch.ones(n, dtype=torch.long, device=self.device)
        )
        self.n_active = int(self.mask.sum())
        self.tgt = torch.full((self.n_active,), target_area_index, dtype=torch.long, device=self.device)
        self.bitmap_resolution = (
            bitmap_resolution
            if bitmap_resolution is not None
            else torch.tensor(list(target_flux.shape), device=self.device)
        )
        planar = scenario.solar_tower.target_areas[0]
        self.plate_dims = planar.dimensions[target_area_index].detach().clone()
        self.pixel_area = float(
            self.plate_dims[0] / target_flux.shape[1] * self.plate_dims[1] / target_flux.shape[0]
        )
        self.initial_motors = self._motors_aimed_at_centre()
        self.scale = self._motor_scale(travel_m)
        log.info(
            f"{self.n_active} heliostats, motor scale per heliostat "
            f"{[round(float(s), 1) for s in self.scale.flatten()]} steps for {travel_m} m on target"
        )

    # ------------------------------------------------------------------ #
    # geometry helpers                                                     #
    # ------------------------------------------------------------------ #
    def _aim_points(self) -> torch.Tensor:
        return self.scenario.solar_tower.get_centers_of_target_areas(
            target_area_indices=self.tgt, device=self.device
        )

    @torch.no_grad()
    def _motors_aimed_at_centre(self) -> torch.Tensor:
        self.hg.activate_heliostats(active_heliostats_mask=self.mask, device=self.device)
        self.hg.align_surfaces_with_incident_ray_directions(
            aim_points=self._aim_points(),
            incident_ray_directions=self.sun.expand(self.n_active, 4),
            active_heliostats_mask=self.mask,
            device=self.device,
        )
        return self.hg.kinematics.active_motor_positions.detach().clone()

    @torch.no_grad()
    def motors_for_offsets(self, offsets: list[tuple[float, float]]) -> torch.Tensor:
        """Motor positions aiming each heliostat at the target centre plus an (east, up) offset [m]."""
        aim = self._aim_points().clone()
        planar = self.scenario.solar_tower.target_areas[0]
        normal = F.normalize(planar.normals[self.target_index, :3].to(self.device), dim=0)
        up = torch.tensor([0.0, 0.0, 1.0], device=self.device)
        e_axis = F.normalize(torch.linalg.cross(up, normal), dim=0)
        u_axis = F.normalize(torch.linalg.cross(normal, e_axis), dim=0)
        for i, (de, du) in enumerate(offsets):
            aim[i, :3] = aim[i, :3] + de * e_axis + du * u_axis
        self.hg.activate_heliostats(active_heliostats_mask=self.mask, device=self.device)
        self.hg.align_surfaces_with_incident_ray_directions(
            aim_points=aim,
            incident_ray_directions=self.sun.expand(self.n_active, 4),
            active_heliostats_mask=self.mask,
            device=self.device,
        )
        return self.hg.kinematics.active_motor_positions.detach().clone()

    @torch.no_grad()
    def _hit_points(self, motors: torch.Tensor) -> torch.Tensor:
        """Where each heliostat's central ray hits the target plane. Shape ``[n_active, 3]``."""
        self.hg.activate_heliostats(active_heliostats_mask=self.mask, device=self.device)
        kin = self.hg.kinematics
        orientations = kin._compute_orientations_from_motor_positions(motors, self.device)
        normal = F.normalize(
            (orientations @ torch.tensor([0.0, -1.0, 0.0, 0.0], device=self.device))[:, :3], dim=-1
        )
        origin = (orientations @ torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device))[:, :3]
        d = F.normalize(self.sun[:, :3], dim=-1).expand_as(normal)
        r = d - 2.0 * (d * normal).sum(-1, keepdim=True) * normal
        planar = self.scenario.solar_tower.target_areas[0]
        centre = planar.centers[self.target_index, :3].to(self.device)
        plane_n = F.normalize(planar.normals[self.target_index, :3].to(self.device), dim=0)
        t = ((centre - origin) @ plane_n) / (r @ plane_n)
        return origin + t.unsqueeze(-1) * r

    @torch.no_grad()
    def _motor_scale(self, travel_m: float) -> torch.Tensor:
        """Motor steps that move the spot by `travel_m` on the target, per heliostat and axis."""
        base = self._hit_points(self.initial_motors)
        scale = torch.zeros_like(self.initial_motors)
        for axis in range(2):
            step = torch.zeros_like(self.initial_motors)
            step[:, axis] = 1.0
            moved = self._hit_points(self.initial_motors + step)
            per_step = (moved - base).norm(dim=-1).clamp_min(1e-9)
            scale[:, axis] = travel_m / per_step
        return scale

    # ------------------------------------------------------------------ #
    # forward pass                                                         #
    # ------------------------------------------------------------------ #
    def _set_sunshape(self, std_mrad: float) -> None:
        rays = self.scenario.light_sources.light_source_list[0].number_of_rays
        self.scenario.light_sources.light_source_list[0] = Sun(
            number_of_rays=rays,
            distribution_parameters={
                "distribution_type": "normal", "mean": 0.0,
                "covariance": (std_mrad / 1000.0) ** 2,
            },
            device=self.device,
        )

    def _trace(self, motors: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = int(mask.sum())
        self.hg.activate_heliostats(active_heliostats_mask=mask, device=self.device)
        self.hg.align_surfaces_with_motor_positions(
            motor_positions=motors, active_heliostats_mask=mask, device=self.device
        )
        tracer = HeliostatRayTracer(
            scenario=self.scenario,
            heliostat_group=self.hg,
            batch_size=min(n, 25),  # cap peak memory when tracing many heliostats
            bitmap_resolution=self.bitmap_resolution,
            dni=self.dni,
            random_seed=self.random_seed,
        )
        bitmaps, intercept, _, _ = tracer.trace_rays(
            incident_ray_directions=self.sun.expand(n, 4),
            active_heliostats_mask=mask,
            target_area_indices=torch.full((n,), self.target_index, dtype=torch.long, device=self.device),
            device=self.device,
        )
        return bitmaps.sum(dim=0), intercept

    def render(self, motors: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Combined flux density [H, W] in W/m^2 and the per-heliostat intercept factors."""
        if self.sunshapes is None:
            bitmaps, intercept = self._trace(motors, self.mask)
        else:
            # One heliostat at a time, each with its own calibrated sunshape.
            rows = torch.nonzero(self.mask, as_tuple=True)[0]
            bitmaps, intercepts = 0.0, []
            for i, row in enumerate(rows):
                one_hot = torch.zeros_like(self.mask)
                one_hot[row] = 1
                self._set_sunshape(self.sunshapes[i])
                b, ic = self._trace(motors[i : i + 1], one_hot)
                bitmaps = bitmaps + b
                intercepts.append(ic)
            intercept = torch.cat(intercepts)
        # ARTIST's bitmaps hold watts PER PIXEL; divide by the pixel area for a flux density.
        return bitmaps / self.pixel_area, intercept

    def motors_from(self, p: torch.Tensor) -> torch.Tensor:
        return self.initial_motors + torch.tanh(p) * self.scale

    # ------------------------------------------------------------------ #
    # optimization                                                         #
    # ------------------------------------------------------------------ #
    def constraints(self, flux: torch.Tensor, intercept: torch.Tensor) -> dict[str, torch.Tensor]:
        """Peak flux, spillage and power penalties, identical for every loss."""
        over = F.relu(flux - self.max_flux_density) / self.max_flux_density
        peak = (over ** 2).mean()
        spill = (1.0 - intercept.mean()) ** 2
        target_power = float(self.target_flux.sum()) * self.pixel_area
        power = ((flux.sum() * self.pixel_area - target_power) / max(target_power, 1e-9)) ** 2
        return {"peak": peak, "spill": spill, "power": power}

    def optimize(
        self,
        loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
        epochs: int = 150,
        lr: float = 0.05,
        lr_final_fraction: float = 0.02,
        log_every: int = 10,
    ) -> dict:
        """Run Adam on the reparameterized motor positions.

        `loss_fn(predicted_flux, target_flux)` returns a scalar; both are W/m^2 bitmaps.
        """
        p = torch.zeros_like(self.initial_motors, requires_grad=True)
        opt = torch.optim.Adam([p], lr=lr)
        history = []
        import math

        for epoch in range(epochs):
            opt.zero_grad()
            motors = self.motors_from(p)
            flux, intercept = self.render(motors)
            data_term = loss_fn(flux, self.target_flux)
            cons = self.constraints(flux, intercept)
            total = data_term + sum(self.weights[k] * v for k, v in cons.items())
            total.backward()
            opt.step()
            frac = 0.5 * (1 + math.cos(math.pi * (epoch + 1) / epochs))
            for g in opt.param_groups:
                g["lr"] = lr * (lr_final_fraction + (1 - lr_final_fraction) * frac)
            history.append(
                {
                    "epoch": epoch,
                    "total": float(total.detach()),
                    "data": float(data_term.detach()),
                    **{k: float(v.detach()) for k, v in cons.items()},
                    "peak_flux": float(flux.max()),
                    "intercept": float(intercept.mean()),
                }
            )
            if epoch % log_every == 0 or epoch == epochs - 1:
                h = history[-1]
                log.info(
                    f"epoch {epoch:3d} total={h['total']:.4e} data={h['data']:.4e} "
                    f"peak={h['peak_flux'] / 1000:.1f} kW/m2 intercept={h['intercept']:.3f}"
                )
        with torch.no_grad():
            motors = self.motors_from(p).detach()
            flux, intercept = self.render(motors)
        return {
            "motors": motors,
            "flux": flux.detach(),
            "intercept": intercept.detach(),
            "history": history,
            "initial_motors": self.initial_motors,
        }
