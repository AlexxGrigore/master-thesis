"""A heliostat's calibration photos as a renderable world, for blocking measurements.

``PhotoWorld`` loads a heliostat's neighbourhood scenario and the real sun positions, targets
and measured focal spots of its benchmark photos. ``blocked_fraction`` then ray-traces one
photo with the neighbours held in a chosen pose and returns the share of rays they block.

Only nominal kinematics are used: the blocked share depends on the geometry (sun, neighbour
silhouettes, line of sight to the target), not on small kinematic errors.
"""

from __future__ import annotations

import functools
import logging

import h5py
import numpy as np
import torch

import config as paths
from artist.flux import get_center_of_mass
from artist.geometry import bitmap_coordinates_to_target_coordinates
from artist.io.paint_calibration_parser import PaintCalibrationDataParser
from artist.raytracing.heliostat_ray_tracer import HeliostatRayTracer
from artist.scenario.scenario import Scenario
from artist.scene.sun import Sun
from blocking_study.blocking_utils import (
    aimed_neighbour_surfaces,
    blocker_rotation_facing_direction,
    manually_rotated_surfaces,
    one_hot_mask,
)
from blocking_study.brute_blocking import exact_blocking
from utils.evaluation import build_heliostat_data_mapping

log = logging.getLogger(__name__)

BLOCKER_TARGET = "receiver"  # neighbours not under test point here (as in the paper's generator)
BLOCKER_MARGIN_M = 0.75  # extra margin of the geometric cone test
SPLITS = ("train", "validation", "test")


@functools.lru_cache(maxsize=3)
def _mapping(split: str) -> dict:
    """Benchmark mapping of one split, indexed by heliostat id (built once per process)."""
    full = build_heliostat_data_mapping(
        paths.BENCHMARK_CSV, paths.CALIBRATION_DIR, paths.REAL_FLUX_DIR, split
    )
    return {hid: (cal, flux) for hid, cal, flux in full}


def _point_to_segments_distance(p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Smallest distance from point ``p`` to any segment ``a[i] -> b[j]``."""
    na, nb = a.shape[0], b.shape[0]
    a = a.unsqueeze(1).expand(na, nb, 3).reshape(-1, 3)
    b = b.unsqueeze(0).expand(na, nb, 3).reshape(-1, 3)
    ab = b - a
    t = (((p - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp_min(1e-12)).clamp(0.0, 1.0)
    return torch.norm(a + t.unsqueeze(-1) * ab - p, dim=-1).min()


class PhotoWorld:
    """One heliostat, its neighbours and its real photo conditions."""

    def __init__(self, heliostat_id: str, device, surface_points: int = 25, rays: int = 3,
                 sun_mrad: float = 3.5) -> None:
        self.hid, self.device = heliostat_id, device
        path = paths.NEIGHBOURHOOD_SCENARIO_TEMPLATE.format(heliostat_id=heliostat_id)
        with h5py.File(path, "r") as fh:
            self.scenario = Scenario.load_scenario_from_hdf5(
                scenario_file=fh, device=device,
                number_of_surface_points_per_facet=torch.tensor([surface_points, surface_points]),
            )
        self.rays_per_point = rays
        self.set_sun(sun_mrad)
        self.hg = self.scenario.heliostat_field.heliostat_groups[0]
        self.hel_idx = self.hg.names.index(heliostat_id)
        self.hel_pos = self.hg.positions[self.hel_idx, :3].detach().cpu()
        self.receiver = self.scenario.solar_tower.target_name_to_index[BLOCKER_TARGET]
        self._load_photos()
        self._blockers: dict[int, list[int]] = {}

    def set_sun(self, std_mrad: float) -> None:
        """Set the sun's angular spread (standard deviation, mrad) and the rays per point."""
        cov = (std_mrad / 1000.0) ** 2
        self.scenario.light_sources.light_source_list[0] = Sun(
            number_of_rays=self.rays_per_point,
            distribution_parameters={"distribution_type": "normal", "mean": 0.0, "covariance": cov},
            device=self.device,
        )
        self.scenario.set_number_of_rays(self.rays_per_point)

    def _load_photos(self) -> None:
        parser = PaintCalibrationDataParser()
        rays, targets, spots, self.split_of = [], [], [], []
        for split in SPLITS:
            cal, flux = _mapping(split)[self.hid]
            _, fs, r, _, _, tm = parser.parse_data_for_reconstruction(
                heliostat_data_mapping=[(self.hid, cal, flux)], heliostat_group=self.hg,
                scenario=self.scenario, device=self.device,
            )
            rays.append(r), targets.append(tm), spots.append(fs)
            self.split_of += [split] * r.shape[0]
        self.rays, self.targets, self.spots = torch.cat(rays), torch.cat(targets), torch.cat(spots)

    @property
    def n_photos(self) -> int:
        return self.rays.shape[0]

    def blockers(self, i: int) -> list[int]:
        """Rows of the neighbours that can touch photo ``i``'s reflected beam (cone test)."""
        if i not in self._blockers:
            self._blockers[i] = self._cone_test(i)
        return self._blockers[i]

    def _cone_test(self, i: int) -> list[int]:
        hg, device = self.hg, self.device
        mask = one_hot_mask(self.hel_idx, 1, hg.number_of_heliostats, device)
        with torch.no_grad():
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=self.spots[i:i + 1].view(1, 4), incident_ray_directions=self.rays[i].view(1, 4),
                active_heliostats_mask=mask, device=device,
            )
            pts = hg.active_surface_points[0, :, :3].detach().cpu()
        pts = pts[:: max(1, pts.shape[0] // 100)]
        planar = self.scenario.solar_tower.target_areas[0]
        k = int(self.targets[i].item())
        centre, normal, dims = (planar.centers[k, :3].cpu(), planar.normals[k, :3].cpu(),
                                planar.dimensions[k].cpu())
        up = torch.tensor([0.0, 0.0, 1.0])
        e_axis = torch.linalg.cross(up, normal)
        e_axis = e_axis / e_axis.norm()
        u_axis = torch.linalg.cross(normal, e_axis)
        u_axis = u_axis / u_axis.norm()
        he, hu = float(dims[0]) / 2.0, float(dims[1]) / 2.0
        samples = torch.stack([centre] + [centre + se * he * e_axis + su * hu * u_axis
                                          for se in (-1.0, 0.0, 1.0) for su in (-1.0, 0.0, 1.0)])
        local = hg.surface_points.detach().cpu()
        radii = torch.linalg.norm(local[:, :, :2], dim=-1).max(dim=1).values
        positions = hg.positions.detach().cpu()[:, :3]
        return [j for j in range(hg.number_of_heliostats) if j != self.hel_idx
                and float(_point_to_segments_distance(positions[j], pts, samples))
                < float(radii[j]) + BLOCKER_MARGIN_M]

    def plate_size(self, i: int) -> tuple[float, float]:
        """Width (east) and height (up) in metres of the target plate of photo ``i``."""
        planar = next(t for t in self.scenario.solar_tower.target_areas if hasattr(t, "dimensions"))
        name = {v: k for k, v in self.scenario.solar_tower.target_name_to_index.items()}[int(self.targets[i].item())]
        w, h = planar.dimensions[planar.names.index(name)].tolist()
        return float(w), float(h)

    def neighbour_surfaces(self, i: int, tilts: dict[int, float], aim: torch.Tensor) -> torch.Tensor:
        """World surfaces of the whole group for photo ``i``: neighbours aimed at the receiver,
        the rows in ``tilts`` turned to face the studied heliostat's line of sight to ``aim``."""
        hg = self.hg
        surfaces = aimed_neighbour_surfaces(hg, self.scenario, self.rays[i], int(self.targets[i].item()),
                                            self.device, target_index_override=self.receiver)
        los = aim.view(-1)[:3].detach().cpu() - self.hel_pos
        for row, tilt in tilts.items():
            surfaces[row] = manually_rotated_surfaces(
                hg, row, blocker_rotation_facing_direction(los, float(tilt))).to(self.device)
        return surfaces

    def render(self, i: int, tilts: dict[int, float] | None = None, aim: torch.Tensor | None = None,
               seed: int = 7, base_offset: torch.Tensor | None = None,
               surfaces: torch.Tensor | None = None) -> tuple[np.ndarray, float, torch.Tensor, torch.Tensor]:
        """Ray-trace photo ``i`` of the studied heliostat with the current kinematics and sun.

        ``tilts`` (row -> tilt, 0 upright facing the beam, 1 horizontal) switches blocking on with
        those rows turned and every other neighbour aimed at the receiver; ``None`` = no blocking.
        ``surfaces`` passes precomputed neighbour surfaces instead (blocking on). ``aim`` defaults
        to the photo's measured focal spot; ``base_offset`` [3] shifts the studied heliostat's
        position (a base-position error of the true kinematics).

        Returns (flux as ``trace_rays`` gives it, row 0 = physical TOP; blocked share in percent;
        centroid ENU [4]; motor positions [2] the heliostat used to aim).
        """
        hg, device, sc = self.hg, self.device, self.scenario
        sun, tgt = self.rays[i:i + 1], self.targets[i:i + 1]
        aim = (self.spots[i:i + 1] if aim is None else aim.view(1, 4)).to(device)
        if surfaces is None and tilts is not None:  # before aligning: it re-aligns the whole field
            surfaces = self.neighbour_surfaces(i, tilts, aim)
        mask = one_hot_mask(self.hel_idx, 1, hg.number_of_heliostats, device)
        with torch.no_grad():
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            if base_offset is not None:
                kin = hg.kinematics
                pad = torch.zeros(1, 1, device=device)
                kin.active_heliostat_positions = kin.active_heliostat_positions + torch.cat(
                    [base_offset.view(1, 3).to(device), pad], dim=1)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=aim, incident_ray_directions=sun, active_heliostats_mask=mask, device=device)
            motors = hg.kinematics.active_motor_positions.detach().clone()[0]
            tracer = HeliostatRayTracer(scenario=sc, heliostat_group=hg, blocking_active=surfaces is not None,
                                        world_size=1, rank=0, batch_size=1, random_seed=seed)
            if surfaces is not None:
                tracer.blocking_heliostat_surfaces_active = surfaces
            with exact_blocking():
                flux, _, _, bf = tracer.trace_rays(incident_ray_directions=sun, active_heliostats_mask=mask,
                                                   target_area_indices=tgt, device=device)
            centroid = bitmap_coordinates_to_target_coordinates(
                bitmap_coordinates=get_center_of_mass(bitmaps=flux, device=device),
                bitmap_resolution=tracer.bitmap_resolution, solar_tower=sc.solar_tower,
                target_area_indices=tgt, device=device)[0]
        blocked = float((1.0 - bf.item()) * 100.0) if surfaces is not None else 0.0
        return flux[0].detach().cpu().float().numpy(), blocked, centroid.detach().cpu(), motors.cpu()

    def blocked_fraction(self, i: int, tilts: dict[int, float] | None) -> float:
        """Share of photo ``i``'s rays blocked by the neighbours (percent).

        ``tilts`` maps neighbour rows to a tilt (0 upright facing the beam, 1 horizontal);
        neighbours not listed point at the receiver. ``None`` switches blocking off.
        """
        if tilts is None:
            return 0.0
        hg, device, sc = self.hg, self.device, self.scenario
        sun, tgt = self.rays[i:i + 1], self.targets[i:i + 1]
        surfaces = aimed_neighbour_surfaces(hg, sc, self.rays[i], int(tgt.item()), device,
                                            target_index_override=self.receiver)
        los = self.spots[i, :3].detach().cpu() - self.hel_pos
        for row, tilt in tilts.items():
            surfaces[row] = manually_rotated_surfaces(
                hg, row, blocker_rotation_facing_direction(los, tilt)).to(device)
        mask = one_hot_mask(self.hel_idx, 1, hg.number_of_heliostats, device)
        with torch.no_grad():
            hg.activate_heliostats(active_heliostats_mask=mask, device=device)
            hg.align_surfaces_with_incident_ray_directions(
                aim_points=self.spots[i:i + 1], incident_ray_directions=sun,
                active_heliostats_mask=mask, device=device)
            tracer = HeliostatRayTracer(scenario=sc, heliostat_group=hg, blocking_active=True,
                                        world_size=1, rank=0, batch_size=1, random_seed=7)
            tracer.blocking_heliostat_surfaces_active = surfaces
            with exact_blocking():
                _, _, _, bf = tracer.trace_rays(incident_ray_directions=sun, active_heliostats_mask=mask,
                                                target_area_indices=tgt, device=device)
        return float((1.0 - bf.item()) * 100.0)
